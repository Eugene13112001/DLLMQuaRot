"""Paired inference and secondary descriptive analyses of H180 A/B."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from extract import OUT, TYPES

def save(rows,name):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')

def load():
    d=pd.read_csv(OUT/'decisions.csv.gz',dtype={'job':str})
    d['native_fp_diff']=d.native.ne(d.fp).astype(int)
    for k in range(4):d['tp'+format(k,'02b')]=(d.native==k).astype(int)
    panel={(q,arm):g.set_index('job').sort_index() for (q,arm),g in d.groupby(['mode','arm'])}
    for key,g in panel.items():
        assert g.index.equals(panel['BF','BF'].index)
    return d,panel

def infer(tests):
    # Every test has one difference per UID. Share bootstrap samples and signs.
    rng=np.random.default_rng(180012)
    n,m=tests.shape
    a=tests.to_numpy(dtype=float)
    assert np.isfinite(a).all()
    point=a.mean(0)
    boot=np.empty((10000,m))
    for j in range(0,len(boot),500):
        weights=rng.multinomial(n,np.full(n,1/n),500)
        boot[j:j+500]=weights@a/n
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    count=np.zeros(m)
    for j in range(50):
        signs=2*rng.integers(0,2,(1000,n),dtype=np.int8)-1
        count+=(abs(signs@a)>=abs(a.sum(0))-1e-10).sum(0)
    p=(count+1)/50001
    rows=[]
    for j,col in enumerate(tests):
        values=a[:,j]
        nz=values[abs(values)>1e-12]
        up=int((nz>0).sum())
        if len(nz)<=16:
            null=np.zeros(1)
            for x in nz:null=np.r_[null+x,null-x]
            p[j]=(abs(null)>=abs(nz.sum())-1e-10).mean()
        leave=(values.sum()-values)/(n-1)
        rows.append(dict(family=col.split('/')[0],test=col,tasks=n,estimate=point[j],lo=lo[j],hi=hi[j],
                         p=p[j],up=up,down=len(nz)-up,loo_min=leave.min(),loo_max=leave.max(),
                         sign_p=binomtest(up,len(nz)).pvalue if len(nz) else 1.))
    out=pd.DataFrame(rows)
    for family,b in out.groupby('family'):
        ranked=b.p.sort_values()
        out.loc[ranked.index,'holm']=np.minimum(1,np.maximum.accumulate(ranked.to_numpy()*np.arange(len(b),0,-1)))
    return out

def describe(d,panel):
    bf=panel['BF','BF']
    q,k=[panel[m,'native'] for m in 'QK']
    strict=((bf.tie+q.tie+k.tie+bf.above+q.above+k.above)==0)
    nontie=(bf.fp_tie+q.fp_tie+k.fp_tie)==0
    balanced=bf.groupby('uid').uid.transform('size')==5
    splits={'all':pd.Series(True,index=bf.index),'strict_native':strict,'no_fp_ties':nontie,
            'common5':balanced,'exclude_pilot':bf.pilot==0}
    for var in ['domain','origin','depth']:
        for val in sorted(bf[var].unique()):splits[f'{var}_{val}']=bf[var]==val
    for dep in range(5):splits[f'common5_depth_{dep}']=balanced&(bf.depth==dep)
    for origin in 'QK':
        splits['strict_'+origin]=strict&(bf.origin==origin)
    metrics=['T','P','any','fp_T','fp_P','fp_any','tie','fp_tie','above','token_margin',
             'pos_margin','conf_shift','conf_spread','compensated','native_fp_diff']
    counts=['tp00','tp01','tp10','tp11','violation','boundary']
    totals=[]; moves=[]; cross=[]
    for name,mask in splits.items():
        for (m,arm),g in panel.items():
            f=g.loc[mask]
            if not len(f):continue
            base=dict(scope=name,mode=m,arm=arm,n=len(f),tasks=f.uid.nunique())
            uid=f.groupby('uid')[metrics].mean().mean()
            totals.append(dict(**base,**f[counts].sum().to_dict(),**f[metrics].mean().to_dict(),
                               **{'task_'+v:uid[v] for v in metrics}))
            if arm not in ('native','BF'):
                orig=panel[m,'native'].loc[mask]
                for field in ('T','P','any','fp_P','fp_T'):
                    x=orig[field]-f[field]
                    moves.append(dict(**base,field=field,baseline=int(orig[field].sum()),after=int(f[field].sum()),
                        fixed=int((x>0).sum()),spoiled=int((x<0).sum()),net=int(x.sum()),task_gain=x.groupby(f.uid).mean().mean()))
        for arm in sorted(set(TYPES.values())-{'BF'}):
            for field in ['P','T','any','fp_P','fp_T']:
                u=panel['Q',arm].loc[mask,field]
                v=panel['K',arm].loc[mask,field]
                cross.append(dict(scope=name,arm=arm,metric=field,n=len(u),Q_only=(u>v).sum(),K_only=(u<v).sum(),
                    both=(u*v).sum(),neither=((u+v)==0).sum(),task_diff=(u-v).groupby(bf.uid).mean().mean()))
    save(totals,'summary')
    save(moves,'recovery')
    save(cross,'paired_quantizers')
    # A position edit need not also recover the BF16 token at that position.
    transitions=[]
    components=[]
    for mode in 'QK':
        cur=panel[mode,'native']
        for arm in sorted(set(TYPES.values())-{'BF','native'}):
            alt=panel[mode,arm]
            matrix=pd.crosstab(cur.native,alt.native).reindex(index=range(4),columns=range(4),fill_value=0)
            for i,j in np.ndindex(4,4):
                transitions.append(dict(mode=mode,arm=arm,before=format(i,'02b'),after=format(j,'02b'),
                                        n=matrix.loc[i,j]))
        for item,one,two in [('KV','K_only','V_only'),('age','old_only','recent_only')]:
            for field in ('P','T','any'):
                a,b,c=panel[mode,one][field],panel[mode,two][field],cur[field]
                for i,j,k in np.ndindex(2,2,2):
                    mask=(a==i)&(b==j)&(c==k)
                    components.append(dict(mode=mode,group=item,field=field,first=i,second=j,
                                           native=k,n=int(mask.sum()),tasks=cur.uid[mask].nunique()))
    save(transitions,'transitions')
    save(components,'components')
    depths=[]
    for (m,arm),g in panel.items():
        if m=='BF':continue
        for field in ['P','T','any','pos_margin','token_margin','conf_shift','conf_spread']:
            t=g.pivot(index='uid',columns='depth',values=field)
            for i,j in [(0,1),(1,2),(2,3),(3,4),(0,4)]:
                common=t[[i,j]].dropna()
                delta=common[j]-common[i]
                depths.append(dict(mode=m,arm=arm,metric=field,early=i,late=j,tasks=len(common),
                    before=common[i].mean(),after=common[j].mean(),delta=delta.mean(),
                    higher=int((delta>0).sum()),lower=int((delta<0).sum())))
    save(depths,'matched_depth')
    bounds=[]
    for (m,arm),g in panel.items():
        if m=='BF':continue
        for eps in ['01','03','10','30','100','actual']:
            s=g[[f'slack_{eps}_{i}' for i in [1,2,3]]].to_numpy()
            feasible=s>=-1e-5
            within=(g.fp==0).to_numpy()|feasible[np.arange(len(g)),np.maximum(g.fp-1,0)]
            bounds.append(dict(mode=m,arm=arm,epsilon=eps,n=len(g),only00=(~feasible.any(1)).sum(),
                reach01=feasible[:,0].sum(),reach10=feasible[:,1].sum(),reach11=feasible[:,2].sum(),
                all4=feasible.all(1).sum(),observed_outside=int((~within).sum()),
                nontrivial=int((g.fp>0).sum()),boundary=int(g.boundary.sum()) if eps=='actual' else None))
    save(bounds,'bounds')
    # Quantities in layers.npz use the exact row order of decisions and kv_features.
    layers=np.load(OUT/'layers.npz')
    layer_rows=[]
    for (m,arm),idx in d.groupby(['mode','arm']).groups.items():
        vals=layers['delta'][idx]
        for j,component in enumerate(['attention','residual']):
            for i,v in enumerate(vals[:,:,j].T):
                layer_rows.append(dict(mode=m,arm=arm,component=component,layer=i,
                     mean=v.mean(),median=np.median(v),p90=np.quantile(v,.9)))
    save(layer_rows,'layer_differences')
    feat=pd.read_csv(OUT/'kv_features.csv.gz',dtype={'job':str})
    kl=[]
    for mode,idx in feat.groupby('mode').groups.items():
        x=layers['kv'][idx]
        for age,age_label in enumerate(['old','recent']):
            for kv,item in enumerate('KV'):
                for layer in range(36):
                    r=x[:,layer,age,kv,:]
                    for i,typ in enumerate(['round','history','total']):
                        z=np.divide(r[:,i],r[:,4],out=np.full(len(r),np.nan),where=r[:,4]>0)
                        kl.append(dict(mode=mode,age=age_label,component=item,layer=layer,error=typ,
                            mean=np.nanmean(z),median=np.nanmedian(z),p90=np.nanquantile(z,.9)))
    save(kl,'layer_kv')
    return splits

def contrasts(panel):
    bf=panel['BF','BF']
    values={}
    endpoints=['P','T','any','pos_margin','token_margin']
    for e in endpoints+['conf_shift','conf_spread']:
        values[f'A/Q_minus_K/{e}']=panel['Q','native'][e]-panel['K','native'][e]
    for e in endpoints:
        gains={}
        for m in 'QK':
            x={arm:panel[m,arm][e] for arm in TYPES.values() if arm!='BF'}
            y=x['native']
            values[f'A/{m}/K_only_minus_V_only/{e}']=x['K_only']-x['V_only']
            values[f'A/{m}/KV_interaction/{e}']=y-x['K_only']-x['V_only']+bf[e]
            values[f'B/{m}/age_interaction/{e}']=y-x['old_only']-x['recent_only']+bf[e]
            values[f'B/{m}/old_minus_recent/{e}']=x['old_only']-x['recent_only']
            values[f'B/{m}/local_KV_interaction/{e}']=y-x['restore_K']-x['restore_V']+x['restore_both']
            for repair in ('restore_K','restore_V','restore_both','old_only'):
                gains[m,repair]=y-x[repair]
                values[f'B/{m}/native_minus_{repair}/{e}']=gains[m,repair]
            values[f'B/{m}/K_gain_minus_V_gain/{e}']=x['restore_V']-x['restore_K']
        for repair in ('restore_both','old_only'):
            values[f'B/Q_minus_K_gain/{repair}/{e}']=gains['Q',repair]-gains['K',repair]
    return pd.DataFrame(values).groupby(bf.uid).mean()

def posthoc(task,tests):
    # Added after seeing the within-quantizer K vs V contrasts. Retain the
    # original families and report the stricter pooled Holm sensitivity too.
    extra=pd.DataFrame({f'A/difference_KV/{e}':
        task[f'A/Q/K_only_minus_V_only/{e}']-task[f'A/K/K_only_minus_V_only/{e}']
        for e in ('P','T')})
    result=infer(extra).rename(columns={'holm':'holm_extra_2'})
    p=pd.concat([tests[tests.family=='A'],result]).set_index('test').p.sort_values()
    adjusted=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    result['holm_expanded_A']=result.test.map(dict(zip(p.index,adjusted)))
    save(result,'posthoc')

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    d,panel=load()
    describe(d,panel)
    task=contrasts(panel)
    from transfer import predict
    task=task.join(predict(panel),validate='1:1')
    task.to_csv(OUT/'task_effects.csv')
    tests=infer(task)
    save(tests,'tests')
    posthoc(task,tests)
    print(tests[tests.test.str.endswith('/P')][['test','estimate','lo','hi','holm']].to_string(index=False))
    print(tests.groupby('family').size())

if __name__=='__main__':main()

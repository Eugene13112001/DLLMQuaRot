"""Paired task cluster bootstrap for dependence of same-state decisions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
O=Path('out/h172_offline')
rng=np.random.default_rng(17201)
def read(k):return pd.read_csv(O/(k+'.csv.gz'),low_memory=False,float_precision='round_trip' if k=='predictions' else None)
def save(x,k):pd.DataFrame(x).to_csv(O/(k+'.csv'),index=False,float_format='%.12g')
def holm(rows):
    a=pd.DataFrame(rows)
    for _,z in a.groupby('family'):
        p=z.p.dropna().sort_values()
        a.loc[p.index,'holm']=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return a
def res(t):
    n,x,y,xy=t.T
    a=x/n;b=y/n;c=xy/n
    v=c-a*b
    with np.errstate(divide='ignore',invalid='ignore'):
        return dict(token=a,order=b,both=c,expected_both=a*b,union=a+b-c,ind_union=a+b-a*b,
            excess=v,phi=v/np.sqrt(a*(1-a)*b*(1-b)),token_if_order=c/b,token_if_same=(a-c)/(1-b),
            risk_ratio=(c/b)/((a-c)/(1-b)),order_if_token=c/a,order_if_same=(b-c)/(1-a))
rows=[];task=[];totals=[];dups=[]
def analyze(s,scope,fam,token='token',order='order'):
    d=s[['mode','uid',token,order]].copy()
    d.columns=['mode','uid','x','y'];d['xy']=d.x*d.y;d['n']=1
    t=d.groupby(['uid','mode'])[['n','x','y','xy']].sum()
    task.append(t.reset_index().assign(scope=scope))
    pair=t.unstack().dropna()
    def summarize(mode,n,r,b):
        for metric in ['phi','excess','token','order','both','expected_both','union','ind_union','token_if_order','token_if_same','risk_ratio','order_if_token','order_if_same']:
            w=b[metric];w=w[np.isfinite(w)]
            if len(w)<9000:continue
            val=r[metric]
            lo,hi=np.quantile(w,[.025,.975])
            # Wald test with task-bootstrap SE. Primary null phi = 0 or difference of phis = 0.
            p=2*ndtr(-abs(val/w.std(ddof=1))) if metric=='phi' and w.std()>0 else np.nan
            rows.append(dict(family=fam,scope=scope,mode=mode,tasks=n,metric=metric,value=val,lo=lo,hi=hi,p=p))
    for mode in 'QK':
        z=t.xs(mode,level='mode').values
        n,x,y,xy=z.sum(0)
        totals.append(dict(scope=scope,mode=mode,tasks=len(z),steps=n,neither=n-x-y+xy,token_only=x-xy,order_only=y-xy,both=xy,**{k:v for k,v in res(z.sum(0)).items() if k!='both'}))
        if len(z)<8:continue
        w=rng.multinomial(len(z),np.full(len(z),1/len(z)),size=10000)
        summarize(mode,len(z),res(z.sum(0)),res(w@z))
    if len(pair)>=8:
        w=rng.multinomial(len(pair),np.full(len(pair),1/len(pair)),size=10000)
        z=[pair.xs(m,level='mode',axis=1).values for m in 'QK']
        def diff(u,v):
            with np.errstate(invalid='ignore'):
                return {k:u[k]-v[k] for k in u}
        summarize('Q-K',len(pair),diff(*[res(a.sum(0)) for a in z]),diff(*[res(w@a) for a in z]))
if __name__=='__main__':
    for src in ['H35','H115','H64','H84','H82','H104']:
        a=read(src)
        before=len(a)
        # One prediction per state and quantizer within a source. Exclude conflicting repeated records.
        ix=['mode','state']
        mask=a.duplicated(ix,keep=False)
        bad=a.loc[mask].groupby(ix).fingerprint.transform('nunique')>1
        a=a.drop(index=bad[bad].index).drop_duplicates(ix)
        dups.append(dict(src=src,initial=before,conflicting=int(bad.sum()),unique=len(a)))
        print(dups[-1],flush=True)
        s=a[a.gate==1]
        if src=='H35':
            analyze(a,'H35_forced','main')
            analyze(a[a.gate==0],'H35_outside','diagnostic')
            analyze(a[(a.g>0)&(a.bg>0)&(a.bmax<=.90)],'H35_untied_both_forced','sensitivity')
            analyze(a,'H35_bf_token','sensitivity','token_bf')
            analyze(s,'H35_gate_bf_token','sensitivity','token_bf')
            analyze(s,'H35_policy_at_q','diagnostic','token','h17')
            for label,t in [('early',a[a.block<1024]),('mid',a[(a.block>=1024)&(a.block<4096)]),('late',a[a.block>=4096])]:
                analyze(t,'H35_'+label,'depth')
            for lo,hi in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,.901)]:
                t=a[(a.qmax>=lo)&(a.qmax<hi)]
                analyze(t,'H35_conf_'+str(lo),'bands')
        if src in ['H64','H84']:
            analyze(a[a.gate==0],src+'_extra','replica')
            analyze(s[(s.m>1e-6)&(s.g>0)&(s.bg>0)],src+'_strict','replica')
        analyze(s,src+'_gate','main' if src=='H35' else 'replica')
    save(dups,'duplicates');save(holm(rows),'statistics');save(totals,'counts')
    pd.concat(task).to_csv(O/'task_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(pd.DataFrame(rows).query("metric=='phi' and family=='main'").to_string(index=False))

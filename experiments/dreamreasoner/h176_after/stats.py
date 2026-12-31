"""Task-weighted contrasts. Shared task bootstrap and centered Rademacher multipliers."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from extract import O,save,np,pd
from functools import lru_cache

N=20000
seed=176032
def holm(p):
    p=np.asarray(p);i=np.argsort(p);a=p.copy()
    a[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))
    return a
def read(n):return pd.read_csv(O/(n+'.csv.gz'),dtype={'key':str})
t=read('pairs')
w=read('windows')
assert len(t)==3744 and w.key.nunique()==len(t)
m='gate P T U actual joint pure mixed edit'.split()
# The two end definitions exclude the same fork block. Their difference includes
# any partially generated final block. No BF16 data are imputed for missing gates.
e=w[w.window=='own_end'].set_index('key')
c=w[w.window=='common_end'].set_index('key')
extra=e.loc[c.index].copy()
extra.window='excess'
for j in 'AB':
    for k in m+['known','borrowed','gate_edit']:
        extra[j+k]-=c[j+k]
        assert extra[j+k].min()>=0
extra.covered=np.minimum(extra.covered,c.covered)
w=pd.concat([w,extra.reset_index()],ignore_index=True)
g=w.merge(t,on='key',validate='m:1')
assert len(g)==len(w)
g['direct']=(g.Aborrowed+g.Bborrowed==0)
g['clean']=(g.A_loop+g.B_loop+g.A_cap+g.B_cap==0)&g.both_end.eq(1)
tail=g[g.window=='tail0'].set_index('key')
g['untouched']=g.Aedit.add(g.Bedit).add(g.key.map(tail.Aedit+tail.Bedit)).eq(0)
g['not_loop']=g.A_loop.add(g.B_loop).eq(0)
g['H17']=g.Aarchive.eq('native')&g.Bsource.eq('H35')
g['swap']=g.design.eq('order')
g=g.copy()
for j in 'AB':
    for k in ['P','T','U','actual','joint']:
        g[j+k+'pct']=100*g[j+k]/g[j+'gate'].replace(0,np.nan)
    g[j+'length']=g[j+'_size']
for k in ['P','T','actual']:
    for j in 'AB':
        g[j+'any'+k]=100*g[j+k].gt(0)
metrics=m+['Ppct','Tpct','Upct','actualpct','jointpct','anyP','anyT','anyactual','length']
for k in metrics:
    valid=g['A'+k].notna()&g['B'+k].notna()
    for j in 'AB':g.loc[~valid,j+k]=np.nan
    g['d'+k]=g['B'+k]-g['A'+k]
g['same_end']=g.key.map(e.covered).eq(1)&g.key.map(c.covered).eq(1)
g.groupby(['design','primary','mode','kind','bench','outcome','window'],dropna=False).agg(
    pairs=('key','size'),covered=('covered','sum'),tasks=('uid','nunique'),eligibleA=('Agate','sum'),eligibleB=('Bgate','sum'),
    knownA=('Aknown','sum'),knownB=('Bknown','sum')).reset_index().to_csv(O/'coverage.csv',index=False)
g['both_known']=g.covered.eq(1)
for j in ['A','B','d']:
    g.loc[~g.both_known,[j+k for k in metrics if k not in ['gate','edit','length']]]=np.nan
cats={'main':g.primary,'all_order':g.swap,'all_BF':g.swap&g.conflict&g.same_prefix.eq(1)&g.preloop.eq(0),
      'one_per_state':g.base,'value':~g.swap}
for col in ('direct','clean','not_loop','untouched','strict','no_follow','H17','same_end'):
    cats[col]=g.primary&g[col].astype(bool)
for col in ('mode','kind','bench'):
    for k in g[col].unique():cats[k]=g.primary&g[col].eq(k)
for k in ['Q','K']:
    for j in ['Pure','Mixed']:cats[k+'_'+j]=cats[k]&cats[j]
fixed=g[g.primary&g.window.eq('b32')&g.both_known].key
cats['fixed32']=g.primary&g.key.isin(fixed)
cats['all_pairs_earliest']=g.key.isin(t[t.design.eq('order')&t.conflict&t.same_prefix.eq(1)&t.preloop.eq(0)]
                       .sort_values(['bl','step','id']).drop_duplicates(['A_sha','B_sha']).key)
main_vars=['P','T','actual']
def family(s,h,k):
    if s=='main' and h in ['b8','common_end'] and k in main_vars:return 'primary'
    if s=='main' and h in ['own_end','excess','common_end'] and k in ['P','T','actual','gate','Ppct','Tpct','length'] and not (k=='length' and h!='own_end'):return 'length'
    if s in ['K','Q'] and h in ['b8','common_end'] and k in main_vars:return 'quantizers'
    return 'explore'

@lru_cache(maxsize=3)
def weights(n):
    rng=np.random.default_rng(seed+n)
    boot=rng.multinomial(n,np.full(n,1/n),size=N).astype(float)
    rand=rng.choice([-1.,1.],size=(N,n))
    return boot,rand

tests=[];sums=[];within=[];task=[]
def contrast(s,h,frame,cols):
    f=frame[frame.outcome.isin(['gain','loss'])]
    if not len(f):return
    idx=sorted(f.uid.unique())
    p=[f[f.outcome==j].set_index('uid').reindex(idx) for j in ['gain','loss']]
    n=len(idx)
    if n<6:return
    boot,rand=weights(n)
    for k in cols:
        a,b=[d['d'+k].to_numpy(dtype=float) for d in p]
        va,vb=np.isfinite(a),np.isfinite(b)
        na,nb=va.sum(),vb.sum()
        if min(na,nb)<5:continue
        ma,mb=np.nanmean(a),np.nanmean(b)
        est=ma-mb
        x=np.nan_to_num(a-ma)/na-np.nan_to_num(b-mb)/nb
        if not x.any():continue
        def sim(z,mask):
            den=boot@mask.astype(float)
            return (boot@np.nan_to_num(z))/np.where(den>0,den,np.nan)
        lo,hi=np.nanpercentile(sim(a,va)-sim(b,vb),[2.5,97.5])
        pval=(1+(abs(rand@x)>=abs(est)-1e-12).sum())/(N+1)
        if pval<0.001:
            rng=np.random.default_rng(seed+10000+n)
            cnt=sum((abs(rng.choice([-1.,1.],size=(5000,n))@x)>=abs(est)-1e-12).sum() for _ in range(100))
            pval=(1+cnt)/500001
        tests.append(dict(scope=s,window=h,metric=k,family=family(s,h,k),gain_tasks=na,loss_tasks=nb,
                 shared=(va&vb).sum(),gain=ma,loss=mb,gain_minus_loss=est,lo=lo,hi=hi,p=pval))
        z=(a-b)[va&vb]
        if len(z)>=6 and s=='main' and k in main_vars+['gate','Ppct','Tpct']:
            rng=np.random.default_rng(seed+len(z))
            q=(1+(np.abs(rng.choice([-1.,1.],(N,len(z)))@z)>=abs(z.sum())-1e-12).sum())/(N+1)
            within.append(dict(window=h,metric=k,tasks=len(z),effect=z.mean(),p=q))

for s,mask in cats.items():
    f=g[mask&g.both_known]
    cols=[side+k for k in metrics for side in ['A','B','d']]
    a=f.groupby(['window','outcome','uid'])[cols].mean().reset_index()
    if s in ['main','K','Q','Pure','Mixed','value']:task.append(a.assign(scope=s))
    z=a.groupby(['window','outcome'])[cols].mean()
    z['tasks']=a.groupby(['window','outcome']).size()
    z['pairs']=f.groupby(['window','outcome']).size()
    z['rate_pairs']=f.groupby(['window','outcome']).dPpct.count()
    z['rate_tasks']=a.groupby(['window','outcome']).dPpct.count()
    sums.append(z.reset_index().assign(scope=s))
    for h,v in a.groupby('window'):
        if s not in ['main','K','Q'] and h not in ['b8','common_end','own_end']:continue
        if s=='main':
            keys=metrics.copy()
            if h!='own_end':keys.remove('length')
            if h=='excess':keys=main_vars+['gate']
        elif s in ['K','Q']:keys=main_vars+['gate','Ppct','Tpct']
        else:keys=main_vars+['gate']
        contrast(s,h,v,keys)
    print(s,len(f),len(tests),flush=True)
z=pd.DataFrame(tests)
z['holm']=z.groupby('family').p.transform(holm)
z['holm_all']=holm(z.p)
z.to_csv(O/'contrasts.csv',index=False)
z=pd.DataFrame(within)
z['holm']=holm(z.p)
z.to_csv(O/'same_tasks.csv',index=False)
pd.concat(sums).to_csv(O/'means.csv',index=False)
save(pd.concat(task),'by_task')
save(g[g.primary][['key','uid','mode','kind','outcome','window','covered','untouched','direct','clean','same_end','diff_tokens','diff_first','blocks']+cols],'panel')
(O/'settings.json').write_text(__import__('json').dumps(dict(seed=seed,N=N,scopes=list(cats)),indent=2))

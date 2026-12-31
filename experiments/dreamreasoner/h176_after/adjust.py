"""Policy-stratified sensitivity. Effect estimates are associations, not causal."""
from extract import O,pd,np
from scipy.stats import t as student
def holm(p):
    p=np.asarray(p);i=np.argsort(p);a=p.copy()
    a[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))
    return a
read=lambda n:pd.read_csv(O/(n+'.csv.gz'),dtype={'key':str})
a=read('panel').merge(read('pairs')[['key','Asource','Bsource','Aarchive','bench','bl','step','A_size','B_size']],on='key',validate='m:1')
a=a[a.covered.eq(1)&a.outcome.isin(['gain','loss'])].copy()
a['policy']=a.Asource.where(a.Aarchive!='native','Native')+'->'+a.Bsource
a['gain']=a.outcome.eq('gain').astype(int)
a['net_restores']=a.dP-a.dactual
a['net_perc']=a.dPpct-a.dactualpct
a['exposure']=(a.Agate+a.Bgate)*0.5
a['length_blocks']=((np.minimum(a.A_size,a.B_size)-a.bl)//32-1)
a['prefix']=np.log1p(a.bl)
a['clean8']=a.key.isin(a[(a.window=='b8')&a.untouched].key)
a.to_csv(O/'changed.csv',index=False)
a.groupby(['window','mode','policy','outcome']).agg(n=('key','size'),tasks=('uid','nunique'),
         P=('dP','mean'),T=('dT','mean'),actual=('dactual','mean'),net=('net_restores','mean'),
         gates=('exposure','mean'),A=('Aactual','mean'),B=('Bactual','mean')).reset_index().to_csv(O/'policies.csv',index=False)
tests=[]
def fit(d,model,metric):
    d=d.dropna(subset=[metric]).copy()
    ids=['policy','mode']+(['bench'] if model!='protocol' else [])
    d=d[d.groupby(ids).gain.transform('nunique')==2].copy()
    if not len(d):return
    dum=pd.get_dummies(d[ids].agg('|'.join,axis=1),dtype=float)
    more=['prefix','exposure','dgate'] if model=='exposure' else []
    mat=np.column_stack([d.gain,dum,d[more]]).astype(float)
    y=d[metric].values
    uid,labels=pd.factorize(d.uid)
    n=len(y);g=len(labels)
    # Weight a task equally within each outcome, preserving the shared uid cluster.
    sw=1/np.sqrt(d.groupby(['uid','outcome']).key.transform('size').to_numpy())
    x=mat*sw[:,None];y=y*sw
    k=np.linalg.matrix_rank(x)
    assert np.linalg.matrix_rank(x[:,1:])==k-1
    inv=np.linalg.pinv(x);coef=inv@y
    score=np.bincount(uid,weights=inv[0]*(y-x@coef))
    se=np.sqrt((score@score)*(n-1)/(n-k)*g/(g-1))
    rad=student.ppf(.975,g-1)*se
    return dict(model=model,metric=metric,rows=n,tasks=g,cells=dum.shape[1],gain=int(d.gain.sum()),loss=int(n-d.gain.sum()),
        coef=coef[0],lo=coef[0]-rad,hi=coef[0]+rad,p=2*student.sf(abs(coef[0]/se),g-1))
for h in ['b8','b64','g32','common_end','own_end']:
    for model in ['protocol','benchmark','exposure']:
        if h=='g32' and model=='exposure':continue
        for metric in ['dP','dT','dactual','dPpct','dTpct','dactualpct','net_restores']:
            r=fit(a[a.window.eq(h)],model,metric)
            if r:tests.append(dict(window=h,**r))
t=pd.DataFrame(tests)
t['holm']=holm(t.p)
t.to_csv(O/'adjusted.csv',index=False)
print(t[t.window.isin(['b64','common_end'])&t.metric.eq('dactual')].round(4).to_string(index=False))
# Tests of a paired difference within each group. Bootstrap and sign flip by task.
rng=np.random.default_rng(17633)
within=[]
for h in ['b8','b64','common_end','own_end']:
    for oo in ['gain','loss']:
        v=a[(a.window==h)&(a.outcome==oo)]
        for metric in ['dP','dT','dactual','dPpct','dTpct','dactualpct','net_restores','dlength']:
            y=v.groupby('uid')[metric].mean().dropna().to_numpy()
            n=len(y)
            l,r=np.quantile(rng.choice(y,(20000,n)).mean(1),[.025,.975])
            hits=sum((np.abs((rng.choice([-1,1],(2500,n))*y).sum(1))>=abs(y.sum())-1e-10).sum() for _ in range(40))
            within.append(dict(window=h,outcome=oo,metric=metric,tasks=n,estimate=y.mean(),lo=l,hi=r,p=(1+hits)/100001))
w=pd.DataFrame(within)
w['holm']=holm(w.p)
w.to_csv(O/'paired_effects.csv',index=False)

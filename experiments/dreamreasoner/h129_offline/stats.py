"""Grouped OOF evaluation. The unit resampled is a task, shared between both modes."""
from fit import D,save
import pandas as pd,numpy as np
rng=np.random.default_rng(12901)
d=pd.read_csv(D/'dataset.csv.gz',low_memory=False)
p=pd.read_csv(D/'predictions.csv.gz')
x=d.merge(p,on=['row','id','uid','mode','kind','fold'],suffixes=('_pos',''),validate='1:m')
assert len(x)==3*len(d) and not x.duplicated(['row','route']).any()
models=list('ABCDEFGHIJ')
def group(z):
    yield 'all','all',z
    for kind,g in z.groupby('kind'):yield 'all',kind,g
    for q,g in z.groupby('mode'):
        yield q,'all',g
        for kind,b in g.groupby('kind'):yield q,kind,b
def metrics(z,m,score='bound',reps=0):
    names=models+[k+'_flip' for k in models]+['old_proxy']
    if score=='absolute':g=z;y=(g['bound']==1).values
    else:g=z[z[score].abs()==1];y=g[score].gt(0).values
    uid,f=np.unique(g.uid,return_inverse=True)
    n=len(uid)
    base=dict(**m,target=score,n=len(g),positive=y.sum(),negative=(~y).sum(),tasks=n)
    if not y.any() or y.all():return [dict(**base,model=k) for k in names]
    a=f[y];b=f[~y]
    S=g[names].values
    assert np.isfinite(S).all()
    comp=S[y,None,:]-S[~y][None,:,:]
    mat=(comp>0)+.5*(comp==0)
    est=mat.mean(axis=(0,1))
    out=[dict(**base,model=k,auc=v,vs_A=v-est[0],acc=((S[:,j]>0)==y).mean()) for j,(k,v) in enumerate(zip(names,est))]
    if not reps or min(len(set(a)),len(set(b)))<4:return out
    # Compact task-pair counts, with ties receiving half weight.
    ia,iax=np.unique(a,return_inverse=True);ib,ibx=np.unique(b,return_inverse=True)
    tab=np.zeros((len(ia),len(ib),len(names)))
    np.add.at(tab,(iax[:,None],ibx[None,:]),mat)
    dist=[]
    for i in range(reps//500):
        w=rng.multinomial(n,np.ones(n)/n,size=500).astype(float)
        den=w[:,a].sum(1)*w[:,b].sum(1)
        w=w[den>0]
        dist.append(((w[:,ia,None]*w[:,None,ib]).reshape(len(w),-1)@tab.reshape(-1,len(names)))/den[den>0,None])
    dist=np.concatenate(dist)
    for arr,val,h,null in [(dist,est,'',.5),(dist-dist[:,0,None],est-est[0],'diff_',0)]:
        lo,hi=np.quantile(arr,[.025,.975],axis=0)
        prob=(1+np.sum(abs(arr-val)>=abs(val-null)-1e-10,axis=0))/(len(arr)+1)
        for j,o in enumerate(out):
            o[h+'lo']=lo[j];o[h+'hi']=hi[j]
            if hi[j]-lo[j]>1e-8:o[h+'p']=prob[j]
    return out
rows=[];cover=[];policy=[]
for route,g in x.groupby('route'):
    for scope,v in [('all',g),('top2',g[g.top2]),('exact',g[g.exact&g.aligned]),('aligned',g[g.aligned]),('historical',g[g['hist']]),('BF_b',g[g.ref=='B']),('both_pending',g[g.both_pending])]:
        for q,k,z in group(v):
            m=dict(route=route,sample=scope,q=q,kind=k)
            if route=='cross':
                cover.append(dict(**m,n=len(z),tasks=z.uid.nunique(),states=z.state.nunique(),graded=z.delta.count(),pos=(z['bound']==1).sum(),neg=(z['bound']==-1).sum(),unresolved=(z['bound']==0).sum(),gain=(z.delta==1).sum(),harm=(z.delta==-1).sum()))
            if scope!='all' and (q!='all' or k!='all'):continue
            for target in ['bound','absolute','immediate','commit','delta']:
                reps=0
                if scope=='all' and target=='bound':reps=20000 if q=='all' and route=='cross' else 5000
                elif q==k=='all' and (target=='bound' or scope=='all'):reps=5000
                rows.extend(metrics(z,m,target,reps))
            for z0 in models+['old_proxy']:
                w=z[z.delta.notna()]
                take=w[z0]>0
                policy.append(dict(**m,model=z0,graded=len(w),choose_B=take.sum(),gain=w.delta[take].eq(1).sum(),harm=w.delta[take].eq(-1).sum(),net=w.delta[take].sum(),native=w.goldA.sum(),selected=np.where(take,w.goldB,w.goldA).sum(),force_B=w.goldB.sum()))
    print('Evaluated',route,flush=True)
t=pd.DataFrame(rows)
core=t[(t.route=='cross')&(t['sample']=='all')&(t.q=='all')&(t.target=='bound')&t.model.isin(models)].copy()
fam=[(i,k) for i in core.index for k in ['p','diff_p'] if k=='p' or core.at[i,'model']!='A']
assert len(fam)==57
fam.sort(key=lambda q:core.at[q[0],q[1]] if pd.notna(core.at[q[0],q[1]]) else 1)
last=0.
for n,(i,k) in enumerate(fam):
    if pd.notna(core.at[i,k]):
        last=min(1.,max(last,(len(fam)-n)*core.at[i,k]))
        t.at[i,k+'_holm57']=last
save(t,'metrics.csv');save(t.loc[core.index],'primary.csv')
save(cover,'coverage.csv');save(policy,'decisions.csv')
print(t.loc[core.index].query("kind=='all'")[['model','auc','lo','hi','p','p_holm57','vs_A','diff_p_holm57']].round(4).to_string(index=False))

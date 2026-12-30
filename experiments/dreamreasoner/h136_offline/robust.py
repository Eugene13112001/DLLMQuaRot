"""Re-estimate the score under task-level sign flips and under ten grouped splits."""
from direct import *
from evaluate import groups
g=labs().query("main==1").reset_index(drop=True)
X=pd.read_csv(D/'features.csv').iloc[g.slot,:-1].values
geom=analyze(np.load(D/'hidden.npy')[g.slot])
ks={k:a[np.ix_(g.slot,g.slot)] for k,a in np.load(D/'kernels.npz').items()}
d=g.delta.to_numpy();ix=np.where(d!=0)[0];n=len(ix);g0=g.iloc[ix]
u,uid=pd.factorize(g0.uid)
R=5000;rng=np.random.default_rng(13601)
sign=rng.choice([-1,1],(R+1,len(uid)));sign[0]=1
y=d[ix]*sign[:,u]
reports=[];foldscores=[];nulls={};pred=pd.read_csv(D/'predictions.csv').iloc[g.slot].reset_index(drop=True)
def aucbatch(label,score):
    rank=rankdata(score,axis=1)
    pos=label>0;cnt=pos.sum(axis=1)
    return ((pos*rank).sum(axis=1)-cnt*(cnt+1)/2)/(cnt*(pos.shape[1]-cnt))
for it in range(10):
    if it:g['fold']=g.uid.map(lambda k:fold(str(it)+'|'+k))
    zs={}
    for name,route,tr,te in splits(g,np.ones(len(g),bool)):
        te=np.intersect1d(te,ix)
        if not len(te):continue
        for tag,k in mats(X[:,:12],geom,ks,tr).items():
            if tag not in ['H','K4','KH'] and it:continue
            a=np.linalg.solve(k[np.ix_(tr,tr)]+2*np.eye(len(tr)),k[np.ix_(tr,te)]).T
            w=zs.setdefault((route,tag),np.zeros((n,len(g))))
            w[np.ix_(np.searchsorted(ix,te),tr)]=a
    for (route,tag),z in zs.items():
        scores=z@d
        if not it:
            err=np.max(abs(scores-pred.loc[ix,route+'_dual_'+tag]))
            assert err < (1e-4 if tag=='geom' else 1e-8),(tag,route,err)
            fit=y@z[:,ix].T
            for q,k,t in groups(g0):
                a=np.searchsorted(ix,t.index)
                if len(t)<10 or t.uid.nunique()<10:continue
                val=aucbatch(y[:,a],fit[:,a]);nulls[route+tag+q+k]=val
                p=min(1.,2.*min((val>=val[0]-1.e-10).mean(),(val<=val[0]+1.e-10).mean()))
                reports.append(dict(route=route,model=tag,mode=q,kind=k,n=len(t),auc=val[0],null_median=np.median(val[1:]),p=p))
        if tag in ['H','K4','KH']:
            delta=d[ix]
            valid=[]
            for j,h in g.iloc[ix].groupby('fold'):
                a=np.searchsorted(ix,h.index);v=auc(delta[a]>0,scores[a])
                if np.isfinite(v):valid.append(v)
            foldscores.append(dict(iteration=it,route=route,model=tag,auc=auc(delta>0,scores),fold_auc=np.mean(valid),n_selected=(scores>0).sum(),net=delta[scores>0].sum()))
    if it in [0,4,9]:print('split',it,flush=True)
df=correction(pd.DataFrame(reports))
save(df,'refit.csv');save(foldscores,'repeated.csv')
np.savez_compressed(D/'refit_null.npz',signs=sign.astype('i1'),**nulls)
print(df[df['mode']=='All'].round(4).to_string(index=False))
print(pd.DataFrame(foldscores).groupby(['route','model']).agg({'auc':['min','median','max'],'fold_auc':'median','net':['min','median','max']}))

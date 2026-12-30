"""Cross-check held-out predictions, inputs and model files from the packaged data."""
from fit import *
from scipy.stats import mannwhitneyu
def csv(x):return pd.read_csv(D/x)
def chk(y,v,a):
    y=np.asarray(y,dtype=bool);v=np.asarray(v)
    if 0<y.sum()<len(y):
        score=mannwhitneyu(v[y],v[~y],method='asymptotic').statistic/y.sum()/(~y).sum()
        assert abs(score-a)<1e-8
    else:assert np.isnan(a)
def close(a,b,t=1e-8):assert np.max(abs(a-b))<t,np.max(abs(a-b))
iv=csv('inventory.csv');s=csv('single.csv.gz');p=csv('predictions.csv');g=labs()
assert len(iv)==572 and len(s)==iv.captures.sum()==82455
assert not s.duplicated(['key','n']).any() and len(p)==841 and (p.slot==g.slot).all()
assert (s.groupby('key').size()==iv.set_index('key').captures.sort_index().loc[sorted(s.key.unique())]).all()
assert sum(csv('coverage.csv').linked)==1465
assert p.groupby('uid').fold.nunique().max()==1
h=decode(np.load(D/'hidden.npy'));f=csv('features.csv')
ks=dict(np.load(D/'kernels.npz'))
for j,layer in enumerate([8,17,26,35]):
    t=h[:,:,j,:];t/=np.linalg.norm(t,axis=-1,keepdims=True)
    t=t.reshape(len(p),-1).astype(float);close(t@t.T/2,ks['L'+str(layer)])
close(ks['H'],sum(ks['L'+str(l)] for l in [8,17,26,35])/4)
act=analyze(np.load(D/'hidden.npy'));close(act,f.values[:,12:-1],1e-5)
w=dict(np.load(D/'models.npz'));n=0
for name,route,tr,te in splits(g,g.main.to_numpy()==1):
    assert np.array_equal(tr,w[name+'_train']) and np.array_equal(te,w[name+'_test'])
    if route=='cross':assert set(p['mode'][tr]).isdisjoint(p['mode'][te])
    for tag,k in mats(f.values[:,:12],act,ks,tr).items():
        b=w[name+'_'+tag]
        close((k[np.ix_(tr,tr)]+2*np.eye(len(tr)))@b,p.loc[tr,['delta','a_changed','b_changed']].values)
        for i,col in enumerate(('dual','revA','revB')):
            target=route+'_'+col+'_'+tag
            if target in p:
                close(k[np.ix_(te,tr)]@b[:,i],p[target].values[te]);n+=len(te)
local=csv('local_predictions.csv.gz');lm=csv('local_metrics.csv')
assert len(local)==85562
s['depth']=np.log1p(s.bl.clip(lower=0));s['distance']=(s.a-s.b).abs();s['gap']=s.pa-s.pb
s['fold']=s.uid.map(fold)
weights=dict(np.load(D/'local_models.npz'));cols=json.loads((D/'local_features.json').read_text())
for side in 'ab':
    t=s[s[side+'_wait']>0].reset_index(drop=True)
    a=local[local.side==side].reset_index(drop=True)
    assert (t[['key','n','uid','fold']]==a[['key','n','uid','fold']]).all().all()
    assert (t[side+'_change']==a.change).all() and ((t[side+'_first']>1)==a.late).all()
    for name,route,tr,te in splits(t,np.ones(len(t),bool)):
        if route=='cross':assert set(t['mode'][tr]).isdisjoint(t['mode'][te])
        for tag,z in cols.items():
            m=len(z);x=t[z].values
            for y in ['change','late']:
                v=weights[f'{name}_{side}_{y}_{tag}']
                close(v[m+1:2*m+1],x[tr].mean(0))
                close(v[-m:],x[tr].std(0).clip(1e-6))
                b=((x[te]-v[m+1:2*m+1])/v[-m:]).clip(-6,6)
                close(expit(v[0]+b@v[1:m+1]),a[route+'_'+y+'_'+tag].values[te]);n+=len(te)
    for r in lm.query("src=='both' and side==@side and route=='cross' and target=='change'").itertuples():
        u=a if r.mode=='All' else a[(a['mode']==r.mode)&(a.kind==r.kind)]
        chk(u.change,u['cross_change_'+r.model],r.auc)
c=csv('controlled_tokens.csv');x=c[c.full==1]
assert (x.keep-x.free==x.delta).all() and [len(x),x.uid.nunique(),x.slot.nunique(),x.actual.sum(),(x.delta!=0).sum()]==[30,14,15,23,14]
dm=dict(np.load(D/'direct_models.npz'))
for (scope,route,tag),u in csv('direct_predictions.csv.gz').groupby(['scope','route','model']):
    k=dm[scope+'_'+route+'_'+tag]
    for key in ['uid','mode'] if route=='cross' else ['uid']:
        y=u[key].to_numpy(dtype=str)
        assert not k[y[:,None]==y].any()
    close(k@u.delta.to_numpy(),u.score.values);n+=len(u)
    t=u[u.delta!=0]
    v=csv('direct_stats.csv').query("scope==@scope and route==@route and model==@tag and mode=='All' and kind=='All'").iloc[0]
    chk(t.delta>0,t.score,v.auc)
for (route,tag),u in csv('bridge_predictions.csv').groupby(['route','model']):
    v=csv('bridge.csv').query("route==@route and model==@tag and kind=='All'").iloc[0]
    chk(u.actual,u.score,v.rev_auc)
    t=u[u.delta!=0];chk(t.delta>0,t.score,v.keep_auc)
t=p[(p.main==1)&(p.delta!=0)]
assert len(t)==145 and t.uid.nunique()==63
for r in csv('refit.csv').itertuples():
    a=t if r.mode=='All' else t[(t['mode']==r.mode)&(t.kind==r.kind)]
    chk(a.delta>0,a[r.route+'_dual_'+r.model],r.auc)
v=dict(verified=True,traces=len(iv),snapshots=len(s),local=len(local),paired=int(p.main.sum()),decisive=len(t),strict=len(x),strict_decisive=int((x.delta!=0).sum()),predictions_verified=n,models=dict(local=len(weights),pair=len(w)-30,direct=len(dm)))
print(v);(D/'validation.json').write_text(json.dumps(v,indent=2))

"""Grouped cross-fitting on pre-choice activations. No BF16 teacher features or future information."""
from scan import D,decode,analyze,save
import numpy as np,pandas as pd,hashlib,os,json,platform,orjson,scipy
from scipy.special import expit
from scipy.stats import rankdata
def fold(u):return int(hashlib.sha256(('H136|'+u).encode()).hexdigest(),16)%5
def auc(y,v):
    y=np.asarray(y,dtype=int);n=y.sum()
    return (rankdata(v)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan
def fit(X,y):
    # Fixed penalty. Intercept excluded. Deterministic Newton logistic regression.
    x=np.column_stack([np.ones(len(X)),X]);b=np.zeros(x.shape[1])
    d=np.eye(len(b))*20;d[0,0]=0
    for _ in range(20):
        p=expit(x@b)
        g=x.T@(p-y)+d@b
        h=x.T@((p*(1-p))[:,None]*x)+d
        change=np.linalg.solve(h,g);b-=change
        if np.max(abs(change))<1e-7:break
    return b
def splits(t,train):
    f=t.fold.values;m=t['mode'].values
    for k in range(5):
        for route in ['pooled','cross']:
            for target in ['All'] if route=='pooled' else ['Q','K']:
                tr=(f!=k)&train&((m!=target) if route=='cross' else True)
                te=(f==k)&((m==target) if route=='cross' else True)
                assert not set(t.uid[tr])&set(t.uid[te])
                if te.sum():yield f'{route}_{target}_{k}',route,np.where(tr)[0],np.where(te)[0]
def norm(X,tr):
    mu=X[tr].mean(0);sd=X[tr].std(0).clip(1e-6)
    return ((X-mu)/sd).clip(-6,6),mu,sd
def auxiliary():
    s=pd.read_csv(D/'single.csv.gz')
    s['fold']=s.uid.map(fold)
    s['distance']=(s.a-s.b).abs();s['depth']=np.log1p(s.bl.clip(lower=0));s['gap']=s.pa-s.pb
    raw='pa pb gap a b step masks distance depth'.split()
    act=[k for k in s if k.startswith(('na','nb','cos','da','db'))]
    assert len(act)==18
    pred=[];weights={}
    for side in 'ab':
        t=s[s[side+'_wait']>0].reset_index(drop=True)
        a=t['key uid mode kind src n fold'.split()].copy();a['side']=side
        a['change']=t[side+'_change'];a['late']=(t[side+'_first']>1).astype(int)
        for tag,cols in [('K4',raw),('H',act),('KH',raw+act)]:
            x=t[cols].to_numpy(float)
            for name,route,tr,te in splits(t,np.ones(len(t),bool)):
                z,mu,sd=norm(x,tr)
                for target in ['change','late']:
                    b=fit(z[tr],a[target].values[tr])
                    a.loc[te,f'{route}_{target}_{tag}']=expit(b[0]+z[te]@b[1:])
                    weights[f'{name}_{side}_{target}_{tag}']=np.r_[b,mu,sd]
        pred.append(a)
        print('aux',side,len(a),flush=True)
    t=pd.concat(pred,ignore_index=True);assert not t.isna().any().any()
    save(t,'local_predictions.csv.gz')
    np.savez_compressed(D/'local_models.npz',**weights)
    (D/'local_features.json').write_text(json.dumps(dict(K4=raw,H=act,KH=raw+act)))
    return t
def labs():
    g=pd.read_csv(D/'pairs.csv.gz')
    g=g.sort_values(['main','primary','exact','id'],ascending=[False,False,False,True])
    ids=g[g.delta.notna()].drop_duplicates('slot').id
    g['additional']=g.id.isin(ids).astype(int)
    g=g.sort_values(['additional','main','primary','id'],ascending=[False,False,False,True]).drop_duplicates('slot').sort_values('slot').reset_index(drop=True)
    assert np.array_equal(g.slot,np.arange(len(g))) and g.main.sum()==636
    g['fold']=g.uid.map(fold);g['role']=np.where(g.main==1,'main',np.where(g.additional==1,'extra','local'))
    return g
def kernels(g):
    v=np.load(D/'hidden.npy');assert v.shape==(841,2,4,4096)
    h=decode(v);l=np.linalg.norm(h,axis=-1);assert np.isfinite(l).all() and (l>0).all()
    z=h/l[...,None]
    layers=[8,17,26,35];ks={}
    for i,layer in enumerate(layers):
        m=z[:,:,i].reshape(len(z),-1).astype(float)
        ks['L'+str(layer)]=m@m.T/2
    ks['H']=np.mean(list(ks.values()),axis=0)
    feat=analyze(v)
    raw='pa pb gap mean std masks step A B dist same_token depth'.split()
    X=g[raw].to_numpy(float)
    names=[f'{p}{i}' for p in ['na','nb','cos'] for i in layers]+[f'{p}{i}' for p in ['da','db'] for i in layers[1:]]
    save(pd.DataFrame(np.column_stack([X,feat]),columns=raw+names).assign(slot=g.slot),'features.csv')
    np.savez_compressed(D/'kernels.npz',**ks)
    return X,feat,ks
def mats(X,geom,ks,tr):
    # Center each kernel at the training mean. Unit mean diagonal on the train fold.
    out={}
    for tag,a in [('K4',X),('geom',geom)]:
        z,m,s=norm(a,tr);out[tag]=z@z.T/z.shape[1]
    for tag,v in ks.items():
        b=v[:,tr].mean(1);c=v-b[:,None]-b[None,:]+b[tr].mean()
        out[tag]=c/np.mean(np.diag(c)[tr])
    out['KH']=(out['K4']+out['H'])/2
    return out
def main():
    g=labs();X,geom,ks=kernels(g);weights={};log=[]
    s=g[['id','uid','mode','kind','slot','row','source','fold','role','main','additional','exact','aligned','free','local','delta','outcome','a_changed','b_changed','timing','a_first','b_first','rank_a','rank_b','ref','review']].copy()
    s['one']=(s.a_changed!=s.b_changed).astype(int)
    s['keep']=np.where(s.one==1,s.delta*(s.b_changed-s.a_changed),np.nan)
    for name,route,tr,te in splits(g,g.main.to_numpy()==1):
        m=mats(X,geom,ks,tr)
        # B-A choice value including neutral outcomes, plus two numeric auxiliary targets.
        y=g.loc[tr,['delta','a_changed','b_changed']].to_numpy(float)
        assert np.isfinite(y).all()
        weights[name+'_train']=tr;weights[name+'_test']=te
        log.append(dict(fit=name,ntrain=len(tr),ntest=len(te),train_tasks=g.uid[tr].nunique(),test_tasks=g.uid[te].nunique(),overlap=0))
        for tag,k in m.items():
            coef=np.linalg.solve(k[np.ix_(tr,tr)]+np.eye(len(tr))*2,y)
            weights[name+'_'+tag]=coef
            for j,target in enumerate(['dual','revA','revB']):
                if target!='dual' and tag not in ['H','K4','KH']:continue
                s.loc[te,f'{route}_{target}_{tag}']=k[np.ix_(te,tr)]@coef[:,j]
    assert np.isfinite(s.filter(regex='pooled_|cross_').values).all()
    np.savez_compressed(D/'models.npz',**weights);save(s,'predictions.csv');save(log,'splits.csv')
    print('choices',s.role.value_counts(),flush=True)
    auxiliary()
    (D/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,orjson=orjson.__version__,scipy=scipy.__version__,folds=5,ridge=2,logistic=20),indent=2))
if __name__=='__main__':main()

"""Five UID folds, source-only training. K/V diagnostics precede block output."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize
from scipy.stats import rankdata
from extract import OUT

def fit(train_x,y,test_x,weights):
    # Fixed regularization, no test-set calibration. Clip extrapolation.
    mu=train_x.mean(0)
    sd=np.maximum(train_x.std(0),1e-6)
    design=lambda x:np.c_[np.ones(len(x)),np.clip((x-mu)/sd,-3,3)]
    x=design(train_x)
    target=np.eye(4)[y]
    def objective(flat):
        w=flat.reshape(x.shape[1],4)
        prob=softmax(x@w,axis=1)
        loss=-weights@np.log(prob[np.arange(len(y)),y])+10*(w[1:]**2).sum()
        grad=x.T@((prob-target)*weights[:,None])
        grad[1:]+=20*w[1:]
        return loss,grad.ravel()
    ans=minimize(objective,np.zeros(x.shape[1]*4),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-11})
    if not ans.success:raise RuntimeError(ans.message)
    w=ans.x.reshape(x.shape[1],4)
    return softmax(design(test_x)@w,axis=1),dict(mean=mu,sd=sd,w=w)

def independent(p):
    t=p[:,2:].sum(1)
    r=p[:,[1,3]].sum(1)
    return np.stack([(1-t)*(1-r),(1-t)*r,t*(1-r),t*r],axis=1)

def auc(y,v):
    n=int(y.sum())
    if not 0<n<len(y):return np.nan
    return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))

def predict(panel):
    feat=pd.read_csv(OUT/'kv_features.csv.gz',dtype={'job':str})
    bf=panel['BF','BF']
    folds=bf.fold.to_numpy()
    common=['g','maxp','masks']
    edges=([.01,.03,.07,.15,.3,.6],[.2,.4,.6,.8],[5,12])
    columns={}; X={}; bins={}; outcomes={}; weights={}; models={}
    for m in 'QK':
        d=panel[m,'native']
        f=feat[feat['mode']==m].set_index('job').loc[d.index]
        assert f.uid.equals(d.uid) and d.uid.equals(bf.uid)
        outcomes[m]=d.native.to_numpy()
        weights[m]=1/d.groupby('uid').uid.transform('size').to_numpy()
        idx=np.zeros(len(d),dtype=int)
        cells=1
        for col,e in zip(common,edges):
            idx=idx*(1+len(e))+np.digitize(d[col],e)
            cells*=1+len(e)
        bins[m]=idx
        # Relative Frobenius errors aggregated over layers. No token IDs, BF logits,
        # measured logit spans, origin mode or cross-arm post-decision quantities.
        total=[k for k in f if k.startswith('all_') and not k.endswith('_cos')]
        aged=[k for k in f if k.startswith(('old_K_','old_V_','recent_K_','recent_V_')) and not k.endswith('_cos')]
        a=np.log1p(100*f[total].to_numpy())
        b=np.log1p(100*f[aged].to_numpy())
        c=d[common].to_numpy().copy()
        c[:,0]=np.log1p(100*c[:,0])
        for model,x,names in [('KV',a,total),('KV_age',np.c_[a,b],total+aged),
                              ('confidence',c,common),('combined',np.c_[c,a,b],common+total+aged)]:
            X[m,model]=x
            columns[model]=names
    for name,v in columns.items():models[name+'_columns']=np.array(v)
    score=[];preds=[];splits=[];effects={}
    for source in 'QK':
        for target in 'QK':
            y=outcomes[target]
            probs={name:np.zeros((len(y),4)) for name in ['prior','H179',*columns]}
            for fold in range(5):
                tr=folds!=fold
                te=~tr
                assert not set(bf.uid[tr]) & set(bf.uid[te])
                ytr=outcomes[source][tr]
                prefix=f'{source}_{fold}_'
                counts=np.bincount(bins[source][tr]*4+ytr,minlength=cells*4).reshape(cells,4)
                prior=(counts.sum(0)+.5)/(len(ytr)+2.)
                tab=(counts+20*prior)/(counts.sum(1,keepdims=True)+20)
                probs['prior'][te]=prior
                probs['H179'][te]=tab[bins[target][te]]
                models[prefix+'H179']=tab
                models[prefix+'prior']=prior
                wt=weights[source][tr]
                for name in columns:
                    pred,params=fit(X[source,name][tr],ytr,X[target,name][te],wt/wt.mean())
                    probs[name][te]=pred
                    for key,v in params.items():models[prefix+name+'_'+key]=v
                splits.append(dict(source=source,target=target,fold=fold,train_rows=len(ytr),test_rows=int(te.sum()),
                                   train_uid=bf.uid[tr].nunique(),test_uid=bf.uid[te].nunique(),uid_overlap=0))
            for name in ['KV_age','H179','combined']:
                probs[name+'_indep']=independent(probs[name])
            loss={}
            for name,p in probs.items():
                assert (p>0).all() and np.allclose(p.sum(1),1)
                ll=-np.log(p[np.arange(len(y)),y])
                loss[name]=pd.Series(ll,index=bf.index).groupby(bf.uid).mean()
                stats=dict(source=source,target=target,model=name,n=len(y),tasks=bf.uid.nunique(),
                    task_logloss=loss[name].mean(),logloss=ll.mean())
                for label,true,v in [('T',y>=2,p[:,2:].sum(1)),('P',y%2==1,p[:,[1,3]].sum(1)),('both',y==3,p[:,3])]:
                    stats['auc_'+label]=auc(true,v)
                    stats['pred_'+label]=v.mean()
                    stats['obs_'+label]=true.mean()
                score.append(stats)
                preds.append(pd.DataFrame(dict(job=bf.index,uid=bf.uid,source=source,target=target,
                    fold=folds,model=name,label=y,p00=p[:,0],p01=p[:,1],p10=p[:,2],p11=p[:,3],logloss=ll)))
            if source!=target:
                for base,candidate in [('prior','KV_age'),('KV','KV_age'),('H179','KV_age'),
                    ('KV_age_indep','KV_age'),('H179_indep','H179'),('confidence','combined'),
                    ('H179','combined'),('combined_indep','combined')]:
                    effects[f'A/transfer_{source}_{target}/{base}_minus_{candidate}']=loss[base]-loss[candidate]
    pd.DataFrame(splits).to_csv(OUT/'splits.csv',index=False)
    pd.DataFrame(score).to_csv(OUT/'transfer.csv',index=False)
    pd.concat(preds).to_csv(OUT/'predictions.csv.gz',index=False)
    np.savez_compressed(OUT/'models.npz',**models)
    return pd.DataFrame(effects)

"""Task-paired inference, transfer, four outcomes and sensitivity slices."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from prepare import O,save
from itertools import product
from collections import defaultdict

rng=np.random.default_rng(181001)
metrics=[]
joint=[]
checks=[]
contrasts={}
def auc(truth,score):
    y=np.asarray(truth,dtype=bool)
    n=y.sum()
    return (rankdata(score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan
def inference():
    results=[]
    byuids=defaultdict(list)
    for k,u in contrasts.items():byuids[tuple(u.index)].append(k)
    for uids,keys in byuids.items():
        x=np.stack([contrasts[k].values for k in keys],axis=1)
        n,m=x.shape
        means=x.mean(0)
        boot=np.empty((10000,m))
        count=np.zeros(m)
        for j in range(0,len(boot),500):
            w=rng.multinomial(n,np.full(n,1/n),500)
            boot[j:j+500]=w@x/n
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for j in range(50):
            s=2*rng.integers(0,2,(1000,n),dtype=np.int8)-1
            count+=(abs(s@x)>=abs(x.sum(0))-1e-10).sum(0)
        for j,k in enumerate(keys):
            a=x[:,j]
            v=a[abs(a)>1e-12]
            p=(count[j]+1)/50001
            if len(v)<=19:
                y=np.zeros(1)
                for t in v:y=np.r_[y+t,y-t]
                p=(abs(y)>=abs(v.sum())-1e-10).mean()
            case,metric,src,dst,comp=k.split('/')
            results.append(dict(case=case,metric=metric,source=src,target=dst,contrast=comp,
                   tasks=n,positive=sum(v>0),negative=sum(v<0),gain=means[j],lo=lo[j],hi=hi[j],p=p))
    r=pd.DataFrame(results)
    p=r.p.sort_values()
    r.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(r),0,-1)))
    r.to_csv(O/'tests.csv',index=False)
    save(pd.DataFrame(contrasts).rename_axis('uid').reset_index(),'task_effects')
    print('tests',len(r),'Holm<.05',(r.holm<.05).sum())
def contrast(key,g,x):
    assert key not in contrasts and np.isfinite(x).all()
    contrasts[key]=pd.Series(np.asarray(x)).groupby(g.uid.to_numpy()).mean()
def score(case,metric,src,dst,g):
    key='/'.join([case,metric,src,dst])+'/'
    meta=dict(case=case,metric=metric,source=src,target=dst,n=len(g),tasks=g.uid.nunique())
    truth=g.truth.to_numpy()
    base=g.base.to_numpy()
    brier=case=='144' and metric=='T'
    y=(truth>.5 if brier else truth<0)
    if metric in ('P','T') and case in ['A','B','age']:
        y=(g.observed%2==1 if metric=='P' else g.observed>=2).to_numpy()
    if case=='144' and metric=='P':
        y=g.state.map(orders[dst]).to_numpy(dtype=bool)
    loss={}
    for name in ['base','sum','norm','absolute','signed','abs_cos','signed_cos','vector']:
        if g[name].isna().all():continue
        pred=g[name].to_numpy()
        assert np.isfinite(pred).all()
        error=abs(pred-truth)**(2 if brier else 1)
        loss[name]=error
        guess=pred>.5 if brier else pred<0
        changed=abs(truth-base)>1e-6
        right=(np.sign(pred-base)==np.sign(truth-base))
        rate=right[changed].mean() if changed.any() else np.nan
        grp=pd.DataFrame({'uid':g.uid.to_numpy(),'loss':error,'hit':guess==y}).groupby('uid').mean()
        metrics.append(dict(meta,model=name,metric_loss='Brier' if brier else 'MAE',task_loss=grp.loss.mean(),
          loss=error.mean(),task_acc=grp.hit.mean(),positive=y.sum(),auc=auc(y,pred if brier else -pred),
          tp=sum(guess&y),fp=sum(guess&~y),tn=sum(~guess&~y),fn=sum(~guess&y),
          delta_direction=rate if not brier else np.nan,
          delta_r=np.corrcoef(pred-base,truth-base)[0,1] if (pred-base).std()>1e-10 and not brier else np.nan))
    for before,after in [('absolute','signed'),('abs_cos','signed_cos'),('norm','signed_cos'),('norm','signed'),('base','sum')]:
        if after not in loss or before not in loss or (before=='norm' and after=='signed' and case!='144'):continue
        if after=='sum' and src!=dst:continue
        contrast(key+before+'_minus_'+after,g,loss[before]-loss[after])
    if case in ['A','B','age'] and metric in ['P','T']:
        for field in ['origin','tie','domain','depth']:
            for val,mask in g.groupby(field).indices.items():
                checks.append(dict(meta,subset=field,value=val,states=len(mask),uids=g.iloc[mask].uid.nunique(),
                    gain=pd.Series((loss['absolute']-loss['signed'])[mask]).groupby(g.uid.to_numpy()[mask]).mean().mean()))
def joint_scores(case,src,dst,d):
    p,t,y=[d[d.metric==m].set_index('state').sort_index() for m in 'PTY']
    assert p.index.equals(t.index) and p.index.equals(y.index)
    truth=p.observed.astype(int)
    variants=['base','sum','absolute','signed','geometry_sum','geometry_signed','vector_sum']
    errs={}
    for label in variants:
        name=label.split('_')[-1]
        a=p[name]
        if label.startswith('geometry'):a=y[name]+np.maximum(-t[name],0)
        if label.startswith('vector'):a=p.vector
        code=(a<0).astype(int)+2*(t[name]<0).astype(int)
        if label=='base':code=p.base_code.astype(int)
        errs[label]=(code!=truth).astype(float)
        for kind,actual in [('fp32',truth),('native',p.native.astype(int))]:
            pred=p.base_native.astype(int) if kind=='native' and label=='base' else code
            result=dict(case=case,source=src,target=dst,model=label,precision=kind,n=len(p),
                        acc=(pred==actual).mean(),task_acc=(pred==actual).groupby(p.uid).mean().mean())
            for i,j in product(range(4),repeat=2):
                result[f'n{i}{j}']=int(((actual==i)&(pred==j)).sum())
            joint.append(result)
    contrast('/'.join([case,'TP',src,dst,'absolute_minus_signed']),p,errs['absolute']-errs['signed'])
if __name__=='__main__':
    df=pd.read_csv(O/'predictions.csv.gz',dtype={'case':str})
    a=pd.read_csv(O/'inputs144.csv.gz')
    orders={m:g.set_index('state').order for m,g in a.groupby('mode')}
    for (case,src,dst),g in df.groupby(['case','source','target']):
        for m,h in g.groupby('metric'):
            score(case,m,src,dst,h)
        if case in ['A','B','age']:joint_scores(case,src,dst,g)
    for name,data in [('metrics',metrics),('joint',joint),('slices',checks)]:
        pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
    inference()

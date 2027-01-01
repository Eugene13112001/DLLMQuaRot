"""Additional, post-hoc native and untied checks. Keep separate from main family."""
import numpy as np
import pandas as pd
import stats as s
from prepare import O,save
from pathlib import Path
df=pd.read_csv(O/'predictions.csv.gz',dtype={'case':str})
records=[]
subsets=[]
jobs=[]
geometry=[]
for (case,src,dst),d in df.groupby(['case','source','target']):
    if case not in ('A','B','age') or src==dst:continue
    p,t=[d[d.metric==m].set_index('state').sort_index() for m in 'PT']
    assert p.index.equals(t.index)
    pred={k:2*(t[k]<0).astype(int)+(p[k]<0).astype(int) for k in ('absolute','signed','sum')}
    key='/'.join([case,'TP',src,dst])+'/'
    meta=dict(case=case,source=src,target=dst)
    y=p.observed
    gy=d[d.metric=='Y'].set_index('state').sort_index()
    assert gy.index.equals(t.index)
    assert np.allclose(p.truth,gy.truth+np.maximum(-t.truth,0))
    for model in ['absolute','signed','sum']:
        margin=gy[model]+np.maximum(-t[model],0)
        code=2*(t[model]<0).astype(int)+(margin<0).astype(int)
        loss=(code!=y).astype(float)
        geometry.append(dict(meta,model=model,task_acc=1-loss.groupby(p.uid).mean().mean(),
                             acc=1-loss.mean(),n=len(y),tasks=p.uid.nunique()))
        if model=='absolute':ref=loss
        if model=='signed':s.contrast(key+'H174_geometry',p,ref-loss)
    for name,keep in [('native',p.tie>=0),('no_ties',p.tie==0)]:
        label=p.native if name=='native' else y
        errs={k:(h!=label).astype(float) for k,h in pred.items()}
        s.contrast(key+name,p[keep],(errs['absolute']-errs['signed'])[keep])
        for k,g in errs.items():
            task=g[keep].groupby(p.uid[keep]).mean()
            subsets.append(dict(meta,subset=name,model=k,n=int(keep.sum()),tasks=len(task),task_acc=1-task.mean()))
    for v in ['origin','domain','depth']:
        for name,c in p.groupby(v):
            for k,g in pred.items():
                correct=g.loc[c.index]==c.observed
                subsets.append(dict(meta,subset=v+'_'+str(name),model=k,n=len(c),tasks=c.uid.nunique(),
                    task_acc=correct.groupby(c.uid).mean().mean()))
    for m,h in [('P',p),('T',t),('R',d[d.metric=='R'].set_index('state').sort_index())]:
        aw,bw=h.effect1,h.effect2
        diff=h.truth-h.base
        for sign,mask in [('same',aw*bw>0),('opposite',aw*bw<0),('zero',aw*bw==0)]:
            if not mask.sum():continue
            jobs.append(dict(meta,metric=m,sign=sign,n=mask.sum(),tasks=h.uid[mask].nunique(),
              mean_absolute_shift=diff[mask].abs().mean(),mean_absolute_sum=(aw+bw)[mask].abs().mean(),
              mean_interaction=(diff-aw-bw)[mask].abs().mean(),switched=((h.base[mask]<0)!=(h.truth[mask]<0)).mean()))
    if case!='B':continue
    for precision,base,end in [('native',p.base_native,p.native),('fp32',p.base_code,p.observed)]:
        for event,eligible,truth in [('recover',base!=0,end==0),('lose',base==0,end!=0)]:
            for k,g in pred.items():
                detect=g==0 if event=='recover' else g!=0
                tp=int((eligible&detect&truth).sum())
                count=int((eligible&detect).sum())
                n=int((eligible&truth).sum())
                records.append(dict(meta,precision=precision,event=event,model=k,eligible=int(eligible.sum()),
                    actual=n,predicted=count,correct=tp,prevalence=n/eligible.sum(),
                    precision_positive=tp/max(count,1),recall=tp/max(n,1)))
pd.DataFrame(records).to_csv(O/'recover.csv',index=False)
pd.DataFrame(subsets).to_csv(O/'subsets.csv',index=False)
pd.DataFrame(jobs).to_csv(O/'interaction.csv',index=False)
pd.DataFrame(geometry).to_csv(O/'geometry.csv',index=False)
# Save into an isolated folder. Do not replace primary results.
s.O=O/'sensitivity'
s.O.mkdir(exist_ok=True)
import prepare
prepare.O=s.O
s.inference()
main=pd.read_csv(O/'tests.csv')
extra=pd.read_csv(s.O/'tests.csv')
pooled=pd.concat([main,extra],ignore_index=True)
p=pooled.p.sort_values()
pooled.loc[p.index,'holm_expanded']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
pooled.to_csv(s.O/'expanded.csv',index=False)

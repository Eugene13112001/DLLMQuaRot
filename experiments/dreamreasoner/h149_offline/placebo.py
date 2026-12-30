"""Conditional placebo: hold outcome, length and total discrepancy count fixed."""
from pathlib import Path
import pandas as pd,numpy as np,os
from regression import holm,save
os.chdir(Path(__file__).parent)
a=pd.read_csv('events.csv')
g=pd.read_csv('history.csv.gz')
rng=np.random.default_rng(14904)
S=20000
out=[];sim=[];follow=[]
for q,x in a[a.reason.eq('eligible')].groupby('quant'):
 y=x.native.values;pr=x.null_alarm.values
 obs=(y[x.alarm==1].mean()-y[x.alarm==0].mean())*100
 z=rng.random((S,len(x)))<pr
 count=z.sum(1);correct=z@y
 assert (count>0).all() and (count<len(x)).all()
 diff=(correct/count-(y.sum()-correct)/(len(x)-count))*100
 sim.append(diff)
 lo,hi=np.quantile(diff,[.025,.975])
 pv=min(1.,2*(1+min((diff>=obs).sum(),(diff<=obs).sum()))/(S+1))
 out.append(dict(q=q,n=len(x),observed=obs,expected=diff.mean(),lo=lo,hi=hi,p=pv))
 t=x[x.alarm.eq(1)&(x.gates>=x.i+16)].copy()
 post=g[['tag','i','cur16']].copy();post['i']-=16
 t=t.merge(post.rename(columns={'cur16':'post'}),on=['tag','i'],validate='1:1')
 follow.append(t[['uid','tag','quant','i','depth','prev16','cur16','post','native']].assign(persistent=(t.post-t.prev16>=3)))
w=pd.DataFrame(out);w['holm']=holm(w.p);save(w,'placebo.csv')
save(pd.DataFrame(np.column_stack(sim),columns=w.q.tolist()),'placebo_draws.csv.gz')
v=pd.concat(follow);save(v,'after16.csv')
print(w.to_string(index=False))
print(v.groupby('quant').agg(n=('tag','size'),before=('prev16','mean'),at=('cur16','mean'),after=('post','mean'),persistent=('persistent','sum')))

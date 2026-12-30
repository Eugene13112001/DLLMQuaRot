"""Audit observable selection and the difference between sensitivity and usefulness."""
from evaluate import rates,holm
import pandas as pd,numpy as np,orjson as js,gzip,json,hashlib
from pathlib import Path
rng=np.random.default_rng(14205)
t=pd.read_csv('averages.csv.gz').query("target=='merge' and subset=='all' and route=='cross' and kind!='unknown' and masks>2").copy()
x=pd.read_csv('features.csv.gz')
assert (t.state.values==x.state.values[t.idx]).all()
t['minp']=x.minp.values[t.idx]
t['rival_margin']=x.margin.values[t.idx]
t['same_id']=x.same.values[t.idx]
def diff(d):
 d=np.asarray(d);n=len(d)
 if n<10:return dict(tasks=n)
 j=d[d!=0];k=len(j)
 if k<=16:
  s=1.-2*((np.arange(2**k)[:,None]>>np.arange(k))&1)
  p=np.mean(abs(s@j)>=abs(d.sum())-1e-10)
 else:
  hits=0
  for _ in range(10):
   s=1.-2*rng.integers(2,size=(2000,k))
   hits+=np.sum(abs(s@j)>=abs(d.sum())-1e-10)
  p=(1+hits)/20001
 lo,hi=np.quantile(rng.choice(d,(5000,n)).mean(1),[.025,.975])
 return dict(tasks=n,mean=d.mean(),lo=lo,hi=hi,p=p)
raw=Path('../h137_offline/blocks.jsonl.gz')
assert hashlib.sha256(raw.read_bytes()).hexdigest()==json.loads(Path('input.json').read_text())['hashes']['137/blocks.jsonl.gz']
pick={};example=[]
for i,l,r in map(js.loads,gzip.open(raw)):
 h,v,p=l[0][:3]
 best=sorted(range(len(h)),key=lambda j:(-p[j],h[j]))[:2]
 a,b=[h[j] for j in best]
 pick[i]=set([a,b])==set([l[0][3][0],r[0][3][0]])
 if i in (212,1016,4557):example.append(dict(positions=h,tokens=v,probs=p,a=a,b=b))
Path('demo.jsonl').write_bytes(b''.join(js.dumps(z)+b'\n' for z in example))
t['deterministic_pair']=t.id.map(pick)
out=[];test=[]
for (m,k),g in t.groupby(['mode','kind']):
 args=dict(mode=m,kind=k)
 for scope,z in [('all',g),('top2',g[g.deterministic_pair]),('strict_top2',g[g.deterministic_pair & g.isolated]),('strict_leader',g[g.leader&g.isolated])]:
  u,v=pd.factorize(z.uid);w=1/np.bincount(u)[u]
  y=z['merge'].values
  if len(set(y))==2:
   out.append(dict(**args,scope=scope,n=len(z),tasks=len(v),positive=y.sum(),**{key:rates(y,z[key].values,w)[0] for key in ['minp','rival_margin','C']}))
 for code,flag in [('below35',g.C<.35),('above65',g.C>=.65),('below50',g.C<.5)]:
  z=g[flag & g.leader & g.delta.notna()]
  test.append(dict(**args,family='grade',test=code,n=len(z),wins=(z.delta==1).sum(),losses=(z.delta==-1).sum(),**diff(z.groupby('uid').delta.mean())))
 p=g[g.leader & g.delta.notna()]
 for label,y in [('sign','delta'),('changed','flip')]:
  vals=p.assign(low=p.C<.35,flip=p.delta.abs()).groupby(['uid','low'])[y].mean().unstack().reindex(columns=[False,True]).dropna()
  test.append(dict(**args,family='contrast',test=label,n=len(p),**diff(vals[True]-vals[False])))
 u=[]
 for uid,h in g.groupby('uid'):
  if h['merge'].nunique()==2:
   u.append([rates(h['merge'].values,h[key].values,np.ones(len(h)))[0] for key in ['minp','C']])
 u=np.asarray(u)
 for name,d in [('per_task',u[:,1]-.5),('per_task_gain',u[:,1]-u[:,0])]:
  test.append(dict(**args,family='same_task',test=name,n=len(g),**diff(d)))
t.to_csv('transfer.csv.gz',index=False)
pd.DataFrame(out).to_csv('selection.csv',index=False)
s=holm(pd.DataFrame(test));s.to_csv('diagnostics.csv',index=False)
print(pd.DataFrame(out).query("scope in ['top2','strict_top2']").round(3).to_string(index=False))
print(s.query("kind=='Pure'").round(5).to_string(index=False))

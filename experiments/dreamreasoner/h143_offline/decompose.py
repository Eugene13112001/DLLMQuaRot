"""Exact symmetric decomposition of raw high-minus-rest net change, not a causal model."""
from prepare import *
t=pd.read_csv('main.csv.gz')
def parts(g):
 q=g.goldA.eq(0).mean()
 return np.array([q,g.fix.mean(),g.harm.mean(),g.delta.mean()])
def breakdown(high,rest):
 q,f,h,net=high-rest
 mq,mf,mh,_=(high+rest)/2
 p=dict(net=net,composition=q*(mf+mh),correction=f*mq,regression=-h*(1-mq))
 assert abs(p['net']-sum([p[k] for k in ('composition','correction','regression')]))<1.e-10
 return p
out=[];u=[]
for (m,k),v in t.groupby(['mode','kind']):
 a=parts(v[v.high]);b=parts(v[~v.high])
 out.append(dict(mode=m,kind=k,wrong_high=a[0],wrong_rest=b[0],**breakdown(a,b)))
 for key,p in v.groupby('uid'):
  z=v[v.uid!=key]
  u.append(dict(mode=m,kind=k,omitted=key,high_net=z[z.high].delta.sum(),**breakdown(parts(z[z.high]),parts(z[~z.high]))))
save(out,'decomposition.csv');save(u,'leave_one_out.csv')
print(pd.DataFrame(out).round(5).to_string(index=False))
print(pd.DataFrame(u).groupby(['mode','kind']).high_net.agg(['min','max']))

"""Local and paired shuffle controls; preserve order of regions and exact counts within each."""
from pathlib import Path
import numpy as np,pandas as pd,os,json
from scipy.stats import betabinom
from regression import holm,save
os.chdir(Path(__file__).parent)
cfg=json.loads(Path('protocol.json').read_text())
N=4999;rng=np.random.default_rng(15002)
d=pd.read_csv('per_trace.csv')
x=d[d.grade&d.windows.gt(0)].copy()
g={k:v.v.to_numpy(dtype=np.int16) for k,v in pd.read_csv('checks.csv.gz').groupby('tag')}
matched=x.groupby('uid').size();matched=set(matched[matched==2].index)
tests=[];summary=[]
# tabulate count threshold: CDF over 16 discrete outcomes at each history
def detect(k,counts,cache):
 h=counts[:,k-17]
 if k not in cache:
    past=np.arange(k-15)
    cut=np.zeros(len(past),int)+17
    for j in range(1,17):
        keep=np.where(cut==17)[0]
        if len(keep):
            cut[keep[betabinom.sf(j-1,16,keep+.5,k-16-keep+.5)<=.10]]=j
    cache[k]=cut
 return counts[:,k-1]-h>=cache[k][h]
cache={}
for width in [0,128,64,32]:
 m=[]
 for r in x.itertuples():
    seq=g[r.tag];n=len(seq);y=np.broadcast_to(seq,(N+1,n)).copy()
    for i in range(0,n,width or n):
        w=y[1:,i:i+(width or n)]
        w[:]=rng.permuted(w,axis=1)
    cs=np.cumsum(y,axis=1,dtype=np.int16)
    alert=np.logical_or.reduce([detect(k,cs,cache) for k in range(48,n+1,16)])
    assert alert[0]==r.ever
    m.append(alert)
 m=np.array(m)
 for subset,sel in [('all',x.uid.notna()),('common',x.uid.isin(matched)),('no_loop',~x.term)]:
    vals={}
    for q in 'QK':
        ix=sel&(x['quant']==q)
        counts=m[ix].sum(axis=0)
        vals[q]=counts/ix.sum()*100
    vals['Q-K']=vals['Q']-vals['K']
    for q,arr in vals.items():
        ref=arr[1:];lo,hi=np.quantile(ref,[.025,.975])
        pv=min(1.,2*(1+min((ref<=arr[0]+1e-10).sum(),(ref>=arr[0]-1e-10).sum()))/(N+1))
        tests.append(dict(width=width,subset=subset,q=q,observed_pct=arr[0],null_pct=ref.mean(),lo=lo,hi=hi,p=pv))
 if width==0 or width==64:
    for (q,b),part in x.groupby(['quant','bench']):
        count=m[x.index.isin(part.index)].sum(axis=0)
        summary.append(dict(width=width,q=q,bench=b,n=len(part),observed=count[0],null=count[1:].mean()))
z=pd.DataFrame(tests);z['holm']=holm(z.p)
save(z,'local_shuffle.csv');save(summary,'shuffle_by_bench.csv')
print(z.query('subset=="all" or (subset=="common" and q=="Q-K")').round(3).to_string(index=False))

"""Conditional null on individual discrepancy count and length; recompute first event and follow-up."""
from pathlib import Path
import numpy as np,pandas as pd,os,json
from scipy.stats import betabinom
from regression import holm,save
os.chdir(Path(__file__).parent)
cfg=json.loads(Path('protocol.json').read_text())
N=cfg['shuffles'];rng=np.random.default_rng(cfg['seed'])
d=pd.read_csv('per_trace.csv')
t=pd.read_csv('checks.csv.gz')

duration=[];tests=[];draws=[]
for q,x in d[d.grade&d.windows.gt(0)].groupby('quant'):
 # Rows are time-ordered trials, not tokens. Precompute possible cutoffs by history length and count.
 trials=[]
 for r in x.itertuples():
    seq=t.loc[t.tag==r.tag,'v'].to_numpy(dtype=np.int16)
    n=len(seq);ends=np.arange(48,n+1,16,dtype=int)
    arr=np.empty((N+1,n),np.int16)
    arr[0]=seq;arr[1:]=rng.permuted(np.broadcast_to(seq,(N,n)),axis=1)
    cs=arr.cumsum(axis=1,dtype=np.int16)
    prev=cs[:,ends-17];counts=cs[:,ends-1]-prev

    key=ends[None,:]*1000+prev
    trials.append((r,ends,prev.copy(),counts,key))
 maxn=max(x.gates)
 assert maxn<1000
 code=np.unique(np.concatenate([w[4].ravel() for w in trials]))
 hist=code%1000;size=code//1000-16
 threshold=np.empty((maxn+1)*1000,dtype=np.int16)
 threshold[code]=17
 for i in range(1,17):
    m=threshold[code]==17
    if not m.any():break
    ok=betabinom.sf(i-1,16,hist[m]+.5,size[m]-hist[m]+.5)<=cfg['cutoff']
    threshold[code[m][ok]]=i
 rows=[]
 ix=np.arange(N+1)
 for r,ends,prev,counts,key in trials:
    alert=counts>=threshold[key]
    yes=alert.any(axis=1);k=alert.argmax(axis=1)
    follow=yes&(k+1<len(ends))
    above=follow&(counts[ix,np.minimum(k+1,len(ends)-1)]/16>(prev[ix,k]+.5)/(ends[k]-15))
    assert yes[0]==r.ever
    if yes[0]:assert ends[k[0]]==r.first_i
    if follow[0]:assert above[0]==(r.next_obs>r.first_mu)
    rows.append(np.column_stack([yes,above,follow&~above]))
 Y=np.asarray(rows)
 f,a,b=Y.sum(axis=0).T
 _,na,nb=np.einsum('ijk,i->kj',Y.astype(float),x.native.to_numpy())
 stats={'any':f,'continued':100*a/(a+b),'accuracy_gap':100*(na/a-nb/b)}
 for metric,z in stats.items():
    ref=z[1:];lo,hi=np.quantile(ref,[.025,.975])
    pv=min(1.,2*min(1+(ref<=z[0]).sum(),1+(ref>=z[0]).sum())/(N+1))
    tests.append(dict(q=q,metric=metric,observed=z[0],null=ref.mean(),lo=lo,hi=hi,p=pv))
 draws.append(pd.DataFrame(stats).assign(q=q,draw=ix))
 # Survival-like counts and correctness at common follow-up times. Changes only observable while still generating.
 e=x[x.ever].copy()
 for n in range(1,7):
    elig=e[e.gates>=e.first_i+16*n]
    for k,j in elig.groupby(elig.run_windows>n):
        duration.append(dict(q=q,additional_windows=n,still_high=int(k),n=len(j),correct=int(j.native.sum()),accuracy=100*j.native.mean(),length=j.length.median()))
z=pd.DataFrame(tests);z['holm']=holm(z.p)
save(z,'shuffle.csv');save(pd.concat(draws),'shuffle_draws.csv.gz');save(duration,'duration.csv')
print(z.round(4).to_string(index=False))
print(pd.DataFrame(duration).query('additional_windows<=3').round(3).to_string(index=False))

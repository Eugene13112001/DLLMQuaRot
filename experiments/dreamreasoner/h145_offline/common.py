import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,pandas as pd,scipy,hashlib,json
from scipy import stats
D=Path(__file__).resolve().parent
os.chdir(D)
def save(x,k):
 pd.DataFrame(x).to_csv(k,index=False,float_format='%.10g',compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
def holm(p):
 p=np.asarray(p); s=np.argsort(p);out=np.empty(len(s))
 out[s]=np.minimum(1,np.maximum.accumulate(np.nan_to_num(p[s],nan=1)*np.arange(len(s),0,-1)))
 return out
def panel():
 a=pd.read_csv('panel.csv.gz')
 a['bf_proxy']=np.log1p(a.bf_len)
 a['changed']=a.delta.abs()
 a['fix']=a.delta.eq(1).astype(float).where(a.native.eq(0))
 a['harm']=a.delta.eq(-1).astype(float).where(a.native.eq(1))
 a['sign']=a.delta.eq(1).astype(float).where(a.delta.abs()==1)
 a['q']=a['mode'].eq('Q').astype(float)
 for b in ['aime','omni','lcb','math']:a['ds_'+b]=a.bench.eq(b).astype(float)
 a['prior_density']=a.gate_prior/(1+a.nb)
 a['has_prior']=(a.gate_prior>0).astype(float)
 a['prior_share']=a.proposal_prior/(1+a.gate_prior)
 a['hs_gap']=a.avg35-a.avg8
 a['hs_motion']=a.drift35-a.drift8
 return a
ds=['ds_aime','ds_math','ds_lcb']
controls=ds+['depth']
local=['hidden','gap','top','dist','margin','step']
lite=['passes32','gate_rate','gate_max','prior_share']
full=lite+['unc','all_unc','revision','write_change','close','peak','burst']
def subsets(a):
 return {'summary':a[a.eligible],'raw':a[a.raw_ok],
         'strict':a[a.eligible&a.strict],'common_domain':a[a.raw_ok&(a.bench!='math')],
         'native':a[a.raw_ok&a.src.eq('H115')],'hidden':a[a.eligible&a.avg35.notna()],
         'motion':a[a.eligible&a.drift35.notna()]}

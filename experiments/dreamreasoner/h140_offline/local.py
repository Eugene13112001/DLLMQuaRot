"""Task-macro paired rank quality. Conditional on the fixed H64 fits."""
import os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
os.chdir(D)
L=[8,17,26,35]
def save(d,k):
 pd.DataFrame(d).to_csv(k,index=False,float_format='%.10g',lineterminator='\n',compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
def holm(t):
 t['holm']=np.nan
 for _,g in t.dropna(subset=['p']).groupby('family'):
  s=g.p.sort_values()
  t.loc[s.index,'holm']=(s*np.arange(len(s),0,-1)).cummax().clip(upper=1)
 return t
def mean_test(x,rng):
 x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x)
 d=dict(tasks=n,mean=x.mean() if n else np.nan)
 if n<6:return d
 boots=x[rng.integers(n,size=(5000,n))].mean(1)
 lo,hi=np.quantile(boots,[.025,.975])
 x=x[x!=0];m=len(x)
 if m<=15:
  signs=1-2*((np.arange(2**m)[:,None]>>np.arange(m))&1)
  p=(np.abs(signs@x)>=abs(x.sum())-1e-12).mean()
 else:
  hits=0
  for _ in range(10):
   s=1.-2*rng.integers(2,size=(2000,m),dtype='int8')
   hits+=np.count_nonzero(abs(s@x)>=abs(x.sum())-1e-12)
  p=(hits+1)/20001
 return dict(**d,lo=lo,hi=hi,p=p)
def load():
 return pd.read_csv('events.csv.gz',low_memory=False)
def corr(x,y):
 x=x-x.mean();y=y-y.mean()
 z=np.linalg.norm(x)*np.linalg.norm(y)
 return x@y/z if z>1e-14 else np.nan
def main():
 a=load()
 rng=np.random.default_rng(14001)
 save(a.groupby(['src','mode','gate','kind']).agg(tasks=('uid','nunique'),n=('uid','size'),ties=('is_tie','sum'),strict=('strict','sum'),
   beyond_top2=('rankbf',lambda s:(s>2).sum()),gap=('gap','mean'),bf_gap=('bfgap','mean'),err=('err','mean'),prefix=('prefix','sum'),first_edit=('edit','sum')).reset_index(),'coverage.csv')
 # Higher score means BF is more likely to prefer the second position.
 unit=[]
 for (src,m,uid),t in a.groupby(['src','mode','uid']):
  kind=t.kind.to_numpy();rank=t.rankbf.to_numpy();gate=t.gate.to_numpy()==1
  e=t.err.to_numpy();gap=t.gap.to_numpy();tie=t.is_tie.to_numpy()
  tags=['main','no_ties','top2','strict_pure','extra'] if src=='H64' else ['main','no_ties','top2','strict_pure']
  for fit in ['both',('Q' if m=='K' else 'K'),m]:
   scheme='pooled' if fit=='both' else 'within' if fit==m else 'transfer'
   scores=[];res=[];ds=[]
   for l in L:
    b=t[f'{fit}_base{l}'].to_numpy();d=t[f'{fit}_dir{l}'].to_numpy()
    scores.extend([b-gap,b+d-gap,d,abs(d),b-d-gap]);res.append(e-b);ds.append(d)
   scores=np.array(scores).T;res=np.array(res).T;ds=np.array(ds).T
   for tag in (tags if fit=='both' else ['main']):
    flag={'main':gate,'no_ties':gate&(tie==0),'top2':gate&(rank<=2),'strict_pure':gate&(t.strict.to_numpy()==1),'extra':~gate}[tag]
    for cat in ['Pure','Mixed','all']:
     if tag=='strict_pure' and cat!='Pure':continue
     pos=kind!='Same' if cat=='all' else kind==cat
     sel=flag&(pos|(kind=='Same'))
     n=int((pos&sel).sum());n0=int(sel.sum())-n
     if not n or not n0:continue
     ranks=rankdata(scores[sel],axis=0)
     auc=((ranks[pos[sel]].sum(0)-n*(n+1)*.5)/(n*n0)).reshape(4,5)
     for j,l in enumerate(L):
      row=dict(src=src,mode=m,uid=uid,scheme=scheme,slice=tag,kind=cat,layer=l,pos=n,neg=n0,base=auc[j,0],full=auc[j,1],direction=auc[j,2],gain=auc[j,1]-auc[j,0])
      row.update(absolute=auc[j,3],reverse=auc[j,4])
      if tag=='main':
       idx=flag if cat=='all' else flag&pos
       z=res[idx,j];d=ds[idx,j]
       row.update(err_mean=e[idx].mean(),proj_mean=d.mean(),mse_base=(z**2).mean(),mse_full=((z-d)**2).mean(),
         residual_r=corr(z,d) if len(d)>=5 else np.nan)
      unit.append(row)
 u=pd.DataFrame(unit);save(u,'task_metrics.csv.gz')
 tests=[]
 for key,b in u.groupby(['src','mode','scheme','slice','kind','layer']):
  src,m,scheme,sl,kind,l=key
  family=f'{src}_{scheme}_{sl}_'+('any' if kind=='all' else 'split')
  rec=dict(src=src,mode=m,scheme=scheme,slice=sl,kind=kind,layer=l,family=family,
           positive=b.pos.sum(),negative=b.neg.sum(),base=b.base.mean(),full=b.full.mean(),direction=b.direction.mean(),
           absolute=b.absolute.mean(),reverse=b.reverse.mean(),r=b.residual_r.mean(),mse_base=b.mse_base.mean(),mse_full=b.mse_full.mean(),err=b.err_mean.mean(),proj=b.proj_mean.mean())
  if src=='H82' and sl in ['main','no_ties','strict_pure','top2']:rec.update(mean_test(b.gain,rng))
  else:rec.update(tasks=len(b),mean=b.gain.mean())
  tests.append(rec)
 tt=holm(pd.DataFrame(tests));save(tt,'layer_tests.csv')
 print(tt.query("src=='H82' and scheme=='pooled' and slice=='main'")[['mode','kind','layer','tasks','base','full','mean','holm','r']].round(5).to_string(index=False))
if __name__=='__main__':main()

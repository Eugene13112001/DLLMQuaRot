from design import *
from scipy.linalg import solve
import scipy,platform
def data():
 d=get('pairs.csv.gz')
 assert len(d)==718
 u,v=design(d,'L');a,b=design(d,'R')
 base=pd.concat([u,a],ignore_index=True);geo=pd.concat([v,b],ignore_index=True)
 assert not base.isna().any().any() and not geo.isna().any().any()
 z=(np.load('vectors.npy').astype(np.uint32)<<16).view('f')
 z/=np.linalg.norm(z,axis=-1,keepdims=True)
 gram={}
 for j,k in enumerate(layers):
  x=np.vstack([z[:,0,j],z[:,1,j]]).astype(float)
  raw=x@x.T
  gram[str(k)]=(raw+np.roll(raw,(len(d),len(d)),axis=(0,1)))/2
 gram['full']=sum(gram.values())/len(layers)
 y=np.vstack([d[[s+'early',s+'flip',s+'dp']].values for s in 'LR'])
 return d,base,geo,gram,y
def splits(d):
 for fold in range(5):
  test=d.fold.eq(fold)
  yield 'pooled',fold,~test,test
  for q in 'KQ':
   yield 'quant_'+q,fold,~test&d['mode'].ne(q),test&d['mode'].eq(q)
 for dom in ['Math','LCB']:
  test=d.domain.eq(dom)
  yield 'domain_'+dom,0,~test,test
  for q in 'KQ':
   yield 'both_'+dom+'_'+q,0,~test&d['mode'].ne(q),test&d['mode'].eq(q)
def mk(base,geo,g,i):
 kernels={}
 for key,v in [('base',base),('geometry',geo)]:
  x=v.values;mean=x[i].mean(0);sd=x[i].std(0);sd[sd<1e-8]=1
  z=np.clip((x-mean)/sd,-5,5)
  kernels[key]=z@z[i].T/z.shape[1]
 kernels['base_geo']=(kernels['base']+kernels['geometry'])/2
 for key,v in g.items():kernels[key]=v[:,i]
 kernels['combined']=(kernels['base']+kernels['full'])/2
 return kernels
def run():
 d,base,geo,g,y=data();n=len(d)
 Path('features.json').write_text(json.dumps(dict(base=list(base),geometry=list(geo),layers=layers,targets=['early','write','dp'],ridge=1,python=platform.python_version(),scipy=scipy.__version__,pandas=pd.__version__,numpy=np.__version__),indent=2))
 fits=[];pred=[];weights={}
 for route,fold,train,test in splits(d):
  assert not set(d.uid[train])&set(d.uid[test])
  i=np.flatnonzero(np.tile(train,2));j=np.flatnonzero(test)
  uid=d.uid.iloc[i%n];w=1/uid.map(uid.value_counts()).to_numpy();w/=w.mean()
  kernels=mk(base,geo,g,i)
  for model,x in kernels.items():
   key='m'+str(len(fits))
   alpha=solve(x[i]+1+np.diag(1/w),y[i],assume_a='pos')
   weights[key]=alpha;weights[key+'_train']=i
   fits.append(dict(key=key,route=route,fold=fold,model=model,train_pairs=len(i)//2,train_tasks=uid.nunique(),test_pairs=len(j),test_tasks=d.uid[test].nunique()))
   p=pd.DataFrame(dict(id=d.id.iloc[j].values,fit=key,route=route,model=model))
   for offset,s in enumerate('LR'):
    r=(x[j+n*offset]+1)@alpha
    for k,target in enumerate(['early','write','dp']):p[s+target]=r[:,k]
   pred.append(p)
  print(route,fold,len(i)//2,len(j),flush=True)
 r=pd.concat(pred,ignore_index=True)
 assert len(r)==n*4*9 and not r.isna().any().any()
 save(r,'predictions.csv.gz');save(fits,'fits.csv')
 np.savez_compressed('weights.npz',**weights)
if __name__=='__main__':run()

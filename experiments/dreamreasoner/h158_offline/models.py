from stats import *
from scipy.linalg import solve
import scipy,platform
def data(export=False):
 h=get('history.csv')
 if export:
  d=get(src(157,'pairs.csv.gz')).copy()
  v=np.load(src(157,'vectors.npy'))
  assert np.array_equal(d.id,h.id)
  save(d[['id','state','uid','mode','kind','bench','domain','fold','n','bl','strict','review','ptL','ptR','p3','gap','mean','change','answer_diff','top_two']],'inputs.csv')
  np.save('vectors.npy',v)
 else:d=get('inputs.csv');v=np.load('vectors.npy')
 assert d.id.equals(h.id) and (d.n==h.n).all()
 d['source']=h.source
 d['mutual']=d.change.eq(2).astype(int);d['changed_grade']=d.answer_diff.where(d.mutual.eq(1))
 for name in ['last','four','all']:d[name]=h[name+'_hits']>0
 z=(v.astype(np.uint32)<<16).view('f').astype(float)
 norms=np.linalg.norm(z,axis=-1);z/=norms[...,None]
 cos=(z[:,0]*z[:,1]).sum(2)
 centers=np.load('history_vectors.npz')['centers'].astype(float)
 def kernel(x):
  x=x.reshape(len(d),-1)
  return x@x.T
 main=kernel(z)/8
 kernels={'H':main}
 features={'P':d[['ptL','ptR','gap','mean','p3']].values,'G':np.c_[cos,np.log(norms.reshape(len(d),-1))]}
 for j,k in enumerate(['last','four','all']):
  kernels['V'+k]=kernel(centers[:,j])/4
  features['P'+k]=h.filter(regex='^'+k+'_p_').values
  features['G'+k]=h.filter(regex='^'+k+'_h_').values
 return d,kernels,features
def matrices(ids,kernels,features):
 x={k:a[:,ids] for k,a in kernels.items()}
 for k,a in features.items():
  m=np.nanmean(a[ids],axis=0);sd=np.nanstd(a[ids],axis=0);sd[sd<1e-8]=1
  z=np.nan_to_num(np.clip((a-m)/sd,-5,5))
  x[k]=(z@z[ids].T)/a.shape[1]
 cur=(x['H']+x['G'])/2
 g={'conf':x['P'],'vectors':x['H'],'hidden':cur,'conf_vectors':x['P']+x['H'],'current':x['P']+cur}
 for k in ['last','four','all']:
  past=(x['G'+k]+x['V'+k])/2
  g['past_'+k]=past+x['P'+k]
  g['conf_'+k]=x['P']+x['P'+k]
  g['joint_'+k]=g['current']+past+x['P'+k]
 return g
def splits(d):
 for label in ['mutual','changed_grade']:
  a=d[label].notna()
  for f in range(5):
   for t in ['all','K','Q']:
    train=a&(d.fold!=f);test=a&(d.fold==f)
    if t!='all':
     train=train&(d['mode']!=t);test=test&(d['mode']==t)
    yield label,'pooled' if t=='all' else 'quant',t,f,train,test
  if label=='mutual':
   for t in ['LCB','Math']:yield label,'domain',t,0,d.domain!=t,d.domain==t
def run():
 d,kernels,features=data(True);weights={};cfg=[];pred=[]
 for label,route,t,f,tr,te in splits(d):
  i,j=map(np.flatnonzero,(tr,te))
  assert len(j) and not set(d.uid[tr])&set(d.uid[te])
  assert d.loc[tr,label].nunique()==2
  u=d.uid[tr];w=1/u.map(u.value_counts()).values;w/=w.mean()
  y=d[label].values[i]
  frame=d.loc[te,['id','uid','mode','kind','domain','fold','source','last','four','all','top_two','strict']].copy()
  frame['route']=route;frame['target']=t;frame['label']=label;frame['y']=d[label][te].astype(int)
  frame['weak']=1-d.loc[te,['ptL','ptR']].max(1)
  for model,x in matrices(i,kernels,features).items():
   key='m'+str(len(cfg))
   alpha=solve(x[i]+1+np.diag(1/w),y,assume_a='pos')
   weights[key]=alpha;weights[key+'_ids']=i
   cfg.append(dict(fit=key,label=label,route=route,target=t,fold=f,model=model,n=len(i),tasks=u.nunique(),pos=int(y.sum()),test=len(j)))
   frame[model]=(x[j]+1)@alpha
  pred.append(frame)
 save(pd.concat(pred),'predictions.csv.gz');save(cfg,'fits.csv')
 np.savez_compressed('weights.npz',**weights)
 Path('fit_sources.json').write_text(json.dumps(refs,indent=2))
 Path('versions.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,seed=15801),indent=2))
 print('fits',len(cfg))
if __name__=='__main__':run()

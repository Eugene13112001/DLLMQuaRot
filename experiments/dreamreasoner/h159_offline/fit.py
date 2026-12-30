from features import *
from scipy.linalg import solve
import scipy,platform
def splits(d,label):
 sel=d[label].notna()
 for route in ['pooled','quant','domain']:
  if label=='grade' and route=='domain':continue
  for target in (['all'] if route=='pooled' else ['Q','K'] if route=='quant' else sorted(d.domain.unique())):
   ok=(d['mode']==target if route=='quant' else d.domain==target if route=='domain' else pd.Series(True,index=d.index))
   for f in ([-1] if route=='domain' else range(5)):
    tr=sel&(~ok if route!='pooled' else True)&(d.fold!=f)
    te=sel&ok&((d.fold==f) if route!='domain' else True)
    assert not set(d.uid[tr])&set(d.uid[te]) and te.sum()>0
    yield route,target,f,np.flatnonzero(tr),np.flatnonzero(te)
def scale(x,i):
 x=np.asarray(x,float);m=np.nanmean(x[i],0);sd=np.nanstd(x[i],0);sd[sd<1e-8]=1
 return np.nan_to_num(np.clip((x-m)/sd,-5,5))/np.sqrt(x.shape[1])
def kernel(x,i):
 y=scale(x,i)
 return y@y[i].T
def design(fx,i,ref=None):
 if ref is not None:
  X={k:kernel(x,i) for k,x in fx.items()}
  P=kernel(ref['P'],i);base=P+(ref['gram'][:,i]+kernel(ref['G'],i))/2
  mat={'h158_conf':P,'h158_current':base}
  for k in ['last','four','all']:
   mat['h158_'+k]=base+kernel(ref['p'+k],i)+(ref['gram'+k][:,i]+kernel(ref['h'+k],i))/2
  c=base+X['state']*.25
  t=c+X['text']*.25
  mat.update(state=c,text=t,links=t+X['links']*.25,exact=t+X['exact']*.25,recent=t+X['recent']*.25,raw=base+X['links']*.25)
  mat['geometry']=t+X['geometry']*.25
  for l in layers:mat['layer'+str(l)]=t+X['layer'+str(l)]*.25
  for k,v in mat.items():yield k,v+1
 else:
  X={k:scale(x,i) for k,x in fx.items()}
  c=np.c_[np.ones(len(X['conf'])),X['conf'],X['state']]
  t=np.c_[c,X['text']*.5]
  yield 'state',c
  yield 'text',t
  for k in ['links','geometry','recent','exact']+['layer'+str(l) for l in layers]:
   yield k,np.c_[t,X[k]*.5]
def fit(which):
 obs=which=='obs';d,t=load(which)
 fx=make(d,t,obs);ref=None
 if which=='pair':
  ref=dict(np.load('baseline.npz'))
  ref['P']=d[['ptL','ptR','gap','mean','p3']].values
 cfg=[];pred=[];weights={}
 for label in (['early'] if obs else ['mutual','grade'] if which=='pair' else ['mutual']):
  labels=[label,'changed'] if obs else [label]
  for route,target,f,i,j in splits(d,label):
   uid=d.uid.iloc[i];w=1/uid.map(uid.value_counts()).values;w/=w.mean()
   y=d.iloc[i][labels].values.astype(float)
   frames=[]
   for a in labels:
    test=d.iloc[j][['id','uid','mode','domain','kind','fold']].copy()
    test['row']=j;test['route']=route;test['target']=target;test['label']=a;test['y']=d[a].values[j].astype(int)
    test['history']=(t.prior.values[j]>0).astype(int)
    test['strict']=d.strict.values[j] if not obs else False
    if which=='pair':test['same_trace']=d.same_trace.values[j]
    if obs:test['source']=d.src.values[j]
    test['weak']=1-(np.where(d.right_first.values[j],d.ptL.values[j],d.ptR.values[j]) if obs else np.maximum(d.ptL.values[j],d.ptR.values[j]))
    frames.append(test)
   for model,x in design(fx,i,ref):
    if ref is not None:coef=solve(x[i]+np.diag(1/w),y,assume_a='pos')
    else:
     a=x[i];b=a.T*w
     coef=solve(b@a+np.eye(x.shape[1]),b@y,assume_a='pos')
    values=x[j]@coef
    key='fit'+str(len(cfg));weights[key]=coef
    cfg.append(dict(fit=key,route=route,target=target,fold=f,labels='+'.join(labels),model=model,n=len(i),tasks=uid.nunique(),test=len(j),hash=sha(i.astype('<i8').tobytes())))
    for l,a in enumerate(frames):a[model]=values[:,l]
   pred+=frames
  print(which,label,len(cfg),flush=True)
 a=pd.concat(pred,ignore_index=True)
 if which=='pair':
  h=get('h158.csv.gz')
  for l,v in [('mutual','mutual'),('grade','changed_grade')]:
   for k in ['pooled','quant','domain']:
    z=a[(a.label==l)&(a.route==k)].sort_values('id')
    b=h[(h.label==v)&(h.route==k)].sort_values('id')
    assert np.array_equal(z.id,b.id)
    for m in ['conf','current','last','four','all']:
     assert np.allclose(z['h158_'+m],b[('joint_' if m in ['last','four','all'] else '')+m],atol=2e-8)
 save(a,'pred_'+which+'.csv.gz');save(cfg,'fits_'+which+'.csv')
 np.savez_compressed('weights_'+which+'.npz',**weights)
 Path('fields_'+which+'.json').write_text(json.dumps({k:list(x) for k,x in fx.items()},indent=1))
if __name__=='__main__':
 for which in sys.argv[1:] or ['pair','full','obs']:fit(which)
 Path('versions.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))

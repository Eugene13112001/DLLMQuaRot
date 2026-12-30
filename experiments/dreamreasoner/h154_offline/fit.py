from scan import *
from scipy.linalg import solve
import scipy,platform
def get(n):return pd.read_csv(n,low_memory=False)
def fold(uid):return int(sha(('14201|'+uid).encode()),16)%5
def design(d,side):
 alt='R' if side=='L' else 'L'
 b=d['distance adj gap masks same mean p3'.split()].copy()
 b['is_left']=int(side=='L')
 b['left_end']=d.L>=24;b['right_end']=d.R>=24
 for prefix,s in [('wait',side),('open',alt)]:
  b[prefix+'_p']=d['pt'+s]
  b[prefix+'_loc']=d[s]
  for key in ['digit','cue','copies','prev','prevp','next','nextp']:b[prefix+'_'+key]=d[s+key]
  b[prefix+'_enddigit']=(d[s]>=24)*d[s+'digit']
 b['signed_gap']=b.wait_p-b.open_p
 for name in ['distance','gap','same','adj','right_end','masks']:b['orient_'+name]=b.is_left*b[name]
 g={}
 for l in layers:
  g[f'cos{l}']=d['cos'+str(l)]
  for key in ['norm']+(['stay','cross'] if l!=8 else []):
   for prefix,s in [('wait',side),('open',alt)]:g[prefix+key+str(l)]=d[s+key+str(l)]
 return b.astype(float),pd.DataFrame(g)
def matrix(d,side=None):
 a,b=design(d,'L');c,h=design(d,'R')
 if side is None:
  return pd.concat([a,c],ignore_index=True),pd.concat([b,h],ignore_index=True)
 mask=d.right_first.to_numpy(bool)
 a.loc[~mask]=c[~mask];b.loc[~mask]=h[~mask]
 return a,b
def run():
 v=get('observed.csv.gz').merge(get('visible.csv.gz'),on=['key','n'],validate='1:1')
 u=get('pairs.csv.gz')
 assert len(v)==81803 and len(u)==841 and u.slot.tolist()==list(range(841))
 assert u.uid.map(fold).equals(u['14201'])
 v['fold']=v.uid.map(fold)
 print(v.groupby('src').size())
 base,hid=matrix(v,'natural')
 pb,ph=matrix(u)
 assert list(base)==list(pb) and list(hid)==list(ph)
 names=dict(basic=list(base),geometry=list(hid))
 def sets(b,h):
  return {k:x.to_numpy(float) for k,x in [('basic',b),('geometry',h),('combined',pd.concat([b,h],axis=1))]}
 X=sets(base,hid);Y=sets(pb,ph)
 # Targets: immediate change and different written value. Never input BF labels, task, order outcome or time waited.
 outcomes=['early','changed']
 labels=v[outcomes].to_numpy(float)
 scores={};one={};weights={};log=[]
 for route in ['transfer','within']:
  for model in X:
   scores[route+'_'+model]=np.full((2*len(u),2),np.nan)
   one[route+'_'+model]=np.full((len(v),2),np.nan)
 kernels=np.load('grams.npz')
 ks={k:kernels[k].astype(float) for k in kernels}
 ks['all']=sum(ks.values())/len(ks)
 # Linear kernels for waiting and prompting positions in that order. Stack delayed L, then delayed R.
 pos=np.r_[2*np.arange(len(u)),2*np.arange(len(u))+1]
 bank={k:(w[np.ix_(pos,pos)]+w[np.ix_(pos^1,pos^1)])*.5 for k,w in ks.items()}
 for layer in bank:scores['paired_'+layer]=np.full((2*len(u),2),np.nan)
 both=pd.concat([u,u],ignore_index=True)
 y=np.vstack([u[['Learly','Lflip']].values,u[['Rearly','Rflip']].values]).astype(float)
 def weighted(df,i):
  ids=df.uid.iloc[i]
  w=1/ids.map(ids.value_counts()).to_numpy()
  return w/w.mean()
 for q in 'QK':
  for k in range(5):
   j=np.flatnonzero((both['mode']==q)&(both['14201']==k))
   r=np.flatnonzero((v['mode']==q)&(v.fold==k))
   for route in ['transfer','within']:
    i=np.flatnonzero((v.fold!=k)&((v['mode']!=q) if route=='transfer' else (v['mode']==q)))
    assert not(set(v.uid.iloc[i])&set(both.uid.iloc[j]))
    w=weighted(v,i)
    for model,x in X.items():
     token=route+'_'+model
     key=f'{token}_{q}_{k}'
     m=x[i].mean(0);sd=x[i].std(0);sd[sd<1e-8]=1
     def prep(a):return np.c_[np.clip((a-m)/sd,-5,5),np.ones(len(a))]
     z=prep(x[i]);a=z.T*w
     coef=solve(a@z+np.diag([100.]*(z.shape[1]-1)+[0.]),a@labels[i],assume_a='pos')
     scores[token][j]=prep(Y[model][j])@coef
     one[token][r]=prep(x[r])@coef
     weights[key+'_coef']=coef;weights[key+'_mean']=m;weights[key+'_sd']=sd
     log.append(dict(key=key,train=len(i),tasks=v.uid.iloc[i].nunique(),held_observed=len(r),held_direct=len(j),source=q if route=='within' else ('Q' if q=='K' else 'K')))
   i=np.flatnonzero((both['mode']!=q)&(both['14201']!=k))
   assert not(set(both.uid.iloc[i])&set(both.uid.iloc[j]))
   w=weighted(both,i)
   for layer,gram in bank.items():
    token='paired_'+layer;key=f'{token}_{q}_{k}'
    alpha=solve(gram[np.ix_(i,i)]+1+np.diag(1/w),y[i],assume_a='pos')
    scores[token][j]=(gram[np.ix_(j,i)]+1)@alpha
    weights[key+'_dual']=alpha;weights[key+'_row']=i
    log.append(dict(key=key,train=len(i),tasks=both.uid.iloc[i].nunique(),held_observed=0,held_direct=len(j),source='Q' if q=='K' else 'K'))
 assert all(np.isfinite(a).all() for a in list(scores.values())+list(one.values()))
 for target in range(2):
  label=outcomes[target]
  for model,z in scores.items():
   left,right=np.split(z[:,target],2)
   u[model+'_'+label+'_L']=left;u[model+'_'+label+'_R']=right
  for model,z in one.items():v[model+'_'+label]=z[:,target]
 save(u,'paired_scored.csv.gz');save(v[['uid','n','mode','key','src','kind','fold','L','R','right_first','Rdigit','Rresult','early','changed']+[k+'_'+l for l in outcomes for k in one]],'single_scored.csv.gz')
 np.savez_compressed('models.npz',**weights)
 save(log,'fits.csv')
 Path('features.json').write_text(json.dumps(names,indent=2))
 Path('versions.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
 print('Fitted',len(log))
if __name__=='__main__':run()

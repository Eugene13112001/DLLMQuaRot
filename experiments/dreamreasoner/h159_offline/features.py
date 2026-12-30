from stats import *
layers=[8,17,26,35]
def fold(uid):return int(sha(('14201|'+uid).encode()),16)%5
def links():
 with np.load('links.npz') as z:t=pd.DataFrame(dict(z))
 assert (t.idx==t.index).all()
 return t.astype(float).replace(-9,np.nan)
def load(which):
 d=get('observed.csv.gz');v=links()
 if which=='obs':
  d['fold']=d.uid.map(fold)
  d['id']=d.index
  return d,v
 key=['key','n','L','R']
 u=get('pairs.csv.gz' if which=='pair' else 'fullpairs.csv.gz')
 a=u.merge(d[key].reset_index(),on=key,how='left',validate='m:1')
 j=a['index'].isna()
 t=v.reindex(a['index']).reset_index(drop=True)
 if j.sum():
  ex=get('extra.csv.gz').set_index('idx',drop=False).replace(-9,np.nan)
  assert len(ex)==j.sum()
  t.loc[j]=ex.loc[t.index[j]].values
 assert not t.prior.isna().any()
 u=u.copy()
 if 'domain' not in u:u['domain']=u.key.map(d.set_index('key').domain.groupby(level=0).first())
 assert u.domain.notna().all()
 u['mutual']=u.Learly*u.Rearly
 u['fold']=u['14201']
 if which=='pair':
  assert u.mutual.eq(u.change==2).all()
  u['grade']=u.answer_diff.where(u.mutual==1)
  g=get('history.csv')
  assert g.id.equals(u.id)
  u['same_trace']=g.source!='aligned'
 return u,t
def make(d,t,obs):
 # for factual data, W is the delayed side, otherwise L. O is the other side.
 left=d.right_first.eq(1).values if obs else np.ones(len(d),bool)
 def side(a,b,w):return np.where(left if w=='W' else ~left,a,b).astype(float)
 def z(k,w):return side(t['L_'+k],t['R_'+k],w)
 p={};base={};ct={};txt={'len':np.log1p(t.length),'count':np.log1p(t.prior),'types':np.log1p(t.types)}
 near={};geom={};direct={};four={};ls={l:{} for l in layers}
 for w in 'WO':
  pt=side(d.ptL,d.ptR,w);p[w]=pt;p[w+'2']=pt**2
  ct[w+'pos']=side(d.L,d.R,w)
  ct[w+'copies']=side(d.Lcopies,d.Rcopies,w)
  txt[w+'count']=np.log1p(side(t.Lcopies_text,t.Rcopies_text,w))
  txt[w+'repeat']=txt[w+'count']>0
  txt[w+'freq']=z('base',w);txt[w+'copies']=np.log1p(z('copies',w))
  txt[w+'recent']=1/(1+z('recent',w)/32)
  for l in layers:
   k=str(l);s=w+k+'_'
   ct[s+'norm']=side(d['Lnorm'+k],d['Rnorm'+k],w)
   ct['cos'+k]=d['cos'+k]
   a={s+f:z(f+k,w) for f in ['sim','other','advantage','different']}
   if w=='W':a[s+'shared']=z('shared'+k,w)
   geom.update(a)
   for f in ['match','oldmatch','flip','written','conf','same']:a[s+f]=z(f+k,w)
   a[s+'lag']=np.log1p(z('dist'+k,w))
   a[s+'margin']=a[s+'same']-a[s+'different']
   a[s+'center']=a[s+'sim']-a[s+'other']
   a[s+'against']=a[s+'match']*(1-pt)
   a[s+'support']=a[s+'sim']*a[s+'match']
   a[s+'competitor']=z('id'+k,w)==side(d.tokR,d.tokL,w)
   near.update(a);ls[l].update(a)
   for key,dst in [('direct',direct),('four',four)]:
    dst[s+'sim']=z(key+k,w);dst[s+'match']=z(key+'match'+k,w)
    dst[s+'both']=dst[s+'sim']*dst[s+'match']
 for k in ['gap','p3','mean']:p[k]=d[k]
 for k in ['distance','same','adj','masks']:ct[k]=d[k]
 ct['step']=d.step;ct['bl']=np.log1p(d.bl.where(d.bl>=0))
 if obs:ct['left']=left
 out={'conf':p,'state':ct,'text':txt,'links':near,'geometry':geom,'exact':direct,'recent':four}
 out.update({'layer'+str(l):v for l,v in ls.items()})
 return {k:pd.DataFrame(x).astype(float) for k,x in out.items()}
def archived():
 # Gram matrices of the current H158 vectors and aggregated history, excluding BF16 features.
 src(158,'models.py')
 # use data exported by H158, without executing the experiment
 h=get(src(158,'history.csv'));v=np.load(src(158,'vectors.npy'))
 a=(v.astype(np.uint32)<<16).view('f').astype(float)
 norm=np.linalg.norm(a,axis=-1);a/=norm[...,None]
 centers=np.load(src(158,'history_vectors.npz'))['centers'].astype(float)
 def dot(x):
  x=x.reshape(len(h),-1)
  return x@x.T
 x=dict(gram=dot(a)/8,G=np.c_[(a[:,0]*a[:,1]).sum(2),np.log(norm.reshape(len(h),-1))])
 for j,k in enumerate(['last','four','all']):
  x['gram'+k]=dot(centers[:,j])/4
  for cat in ['p','h']:x[cat+k]=h.filter(regex='^'+k+'_'+cat+'_').values
 np.savez_compressed('baseline.npz',**x)
 save(h,'history.csv');save(get(src(158,'predictions.csv.gz')),'h158.csv.gz')
 Path('baseline_sources.json').write_text(json.dumps(refs,indent=2))
if __name__=='__main__':archived()

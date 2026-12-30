"""Measure state movement at the SAME positions on adjacent passes. Retrospective only."""
from local import *
import zipfile,gzip,hashlib,struct,orjson
P=Path.home()/'Downloads';H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip';U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
z=zipfile.ZipFile(Z);raw=Z.open('rb')
def offset(name):
 f=z.getinfo(name);assert f.compress_type==zipfile.ZIP_STORED
 raw.seek(f.header_offset);head=raw.read(30)
 assert head[:4]==b'PK\x03\x04'
 return f.header_offset+30+sum(struct.unpack('<HH',head[26:]))
a=pd.read_csv('sites.csv.gz')
a=a[(a.lag==1)&(a.old_edit==0)].copy()
e=load().set_index(['key','n'])
iv=pd.read_csv('inventory.csv').set_index('key')
m=dict(np.load('axes.npz'))
out=[]
for k,g in a.groupby('key'):
 h64=g.src.iloc[0]=='H64'
 if h64:
  tr=(H/k/'trace.jsonl.gz').read_bytes();f=(H/k/'hidden.bf16').open('rb');base=0
 else:
  tr=z.read(U+k+'/trace.jsonl.gz');f=raw;base=offset(U+k+'/hidden.bf16')
 assert hashlib.sha256(tr).hexdigest()==iv.at[k,'sha']
 need=set(g.n)|set(g.prev);slots={}
 for n,ln in enumerate(gzip.decompress(tr).splitlines(),1):
  if n in need:
   j=orjson.loads(ln)
   cap=j.get('capture')
   slots[n]=(cap['offset'],cap['positions']) if cap else (j['h64_index']*32*32768,list(range(32)))
 def take(n,x,y):
  o,p=slots[n]
  if x not in p or y not in p:return None
  f.seek(base+o)
  v=np.frombuffer(f.read(len(p)*32768),dtype='<u2').reshape(4,len(p),4096)
  x=(v[:,[p.index(x),p.index(y)]].astype('uint32')<<16).view('float32')
  x=x/np.linalg.norm(x,axis=2,keepdims=True)
  return x[:,0]-x[:,1]
 for b in g.itertuples():
  d=e.loc[k,b.n]
  v=take(b.prev,b.x,b.y);w=take(b.n,b.x,b.y)
  assert w is not None
  r=dict(uid=b.uid,key=k,src=b.src,mode=b.mode,n=b.n,kind=b.kind,available=int(v is not None),top2=int(d.qb==b.y),untied=int(b.tie_free),
         prior_same=int(b.prior_same_order),stable=int(b.all_stable),actual=(b.q1-b.b1)-(b.q0-b.b0))
  for j,l in enumerate(L):
   s=f'{int(d.fold)}_both_{l}'
   ax=m[s+'_beta'][:,1]
   if r['top2']:
    assert np.isclose((w[j]-m[s+'_xm'])@ax,d['both_dir'+str(l)],atol=2e-7)
   if v is None:continue
   delta=w[j]-v[j]
   r['proj'+str(l)]=delta@ax
   r['norm'+str(l)]=np.linalg.norm(delta)
   r['cos'+str(l)]=(delta@ax)/(np.linalg.norm(ax)*np.linalg.norm(delta)) if np.linalg.norm(delta)>0 else np.nan
  out.append(r)
 if h64:f.close()
raw.close();z.close()
a=pd.DataFrame(out)
save(a,'motion.csv.gz')
rng=np.random.default_rng(14008)
tests=[]
for (src,mode),g in a[a.available==1].groupby(['src','mode']):
 for sl,u in [('all',g),('top2',g[g.top2==1]),('untied',g[g.untied==1]),('new',g[(g.untied==1)&(g.prior_same==1)]),
              ('stable_new',g[(g.untied==1)&(g.prior_same==1)&(g.stable==1)])]:
  for kind in ['Pure','Mixed','token_only','clean']:
   b=u[u.kind==kind]
   if b.empty:continue
   for l in L:
    z=b[b.actual.ne(0)&b['proj'+str(l)].ne(0)]
    matched=(z.actual*z['proj'+str(l)]>0).groupby(z.uid).mean()
    tests.append(dict(family=src+'_'+sl,src=src,mode=mode,kind=kind,layer=l,slice=sl,n=len(b),nz=len(z),fraction=matched.mean(),**mean_test(matched-.5,rng)))
t=holm(pd.DataFrame(tests))
save(t,'motion_tests.csv')
print(a.groupby(['src','mode','kind']).available.agg(['size','sum']))
print(t.query("src=='H82' and slice=='all' and kind=='Pure'").round(5).to_string(index=False))

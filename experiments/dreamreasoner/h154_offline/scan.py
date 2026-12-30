"""Read the H64/H82 archive once, following the H140 layout. Keep pre-action geometry."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,zipfile,hashlib,gzip,itertools,json
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
os.chdir(D)
P=Path.home()/'Downloads'
H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
layers=[8,17,26,35]
def sha(b):return hashlib.sha256(b).hexdigest()
def save(a,n):pd.DataFrame(a).to_csv(n,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':2} if n.endswith('gz') else None)
refs={}
def src(h,k):
 d=D.parent/('h%d_offline'%h)
 f=d/k
 digest=sha(f.read_bytes())
 assert digest=={s[66:]:s[:64] for s in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[k]
 refs[str(h)+'/'+k]=digest
 return f
def geom(a):
 # [batch, left/right, layer, hidden]. Each layer is a pre-decision snapshot.
 a=(a.astype(np.uint32)<<16).view('f')
 norm=np.linalg.norm(a,axis=-1)
 assert np.isfinite(norm).all() and (norm>0).all()
 a/=norm[...,None]
 dot=lambda x,y:(x*y).sum(-1)
 z={}
 for i,l in enumerate(layers):
  x,y=a[:,0,i],a[:,1,i]
  z[f'cos{l}']=dot(x,y)
  for j,k in enumerate('LR'):
   z[f'{k}norm{l}']=np.log(norm[:,j,i])
   if i:
    prev=a[:,j,i-1]
    z[f'{k}stay{l}']=dot(a[:,j,i],prev)
    z[f'{k}cross{l}']=dot(a[:,j,i],a[:,1-j,i-1])
 return pd.DataFrame(z)
def basic(h,t,p,L,R):
 i=h.index(L);j=h.index(R)
 rest=[k for k in range(len(h)) if k not in [i,j]]
 row=dict(L=L,R=R,ptL=p[i],ptR=p[j],tokL=t[i],tokR=t[j],distance=R-L,adj=int(R-L==1),gap=abs(p[i]-p[j]),same=int(t[i]==t[j]),
          masks=len(h),p3=max([p[k] for k in rest]+[0]),mean=sum(p)/len(h))
 for u,k in [(i,'L'),(j,'R')]:
  row[k+'copies']=sum(t[b]==t[u] for b in rest)
  for sign,side in [(-1,'prev'),(1,'next')]:
   dist,pr=min([(abs(h[b]-h[u]),p[b]) for b in rest if (h[b]-h[u])*sign>0],default=(32,0))
   row[k+side]=1/dist;row[k+side+'p']=pr/dist
 return row
def one(r):
 if r.src=='H64':
  tr=(H/r.key/'trace.jsonl.gz').read_bytes();buf=(H/r.key/'hidden.bf16').read_bytes()
 else:
  with zipfile.ZipFile(Z) as z:
   tr=z.read(U+r.key+'/trace.jsonl.gz');buf=z.read(U+r.key+'/hidden.bf16')
 assert sha(tr)==r.sha and sha(buf)==r.hidden_sha and len(buf)==r.bytes
 v=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
 off=0;rows=[];inds=[];skip=0
 for bl,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),lambda p:p[1]['block']):
  group=list(g)
  for u,(n,a) in enumerate(group):
   h,t,p,ch=a['hidden'],a['tokens'],a['probs'],a['chosen']
   cap=a.get('capture')
   if not cap and a.get('h64_index') is None:continue
   pos=cap['positions'] if cap else list(range(32))
   assert off*8192==(cap['offset'] if cap else a['h64_index']*32*32768)
   start=off;off+=4*len(pos)
   rank=sorted(range(len(h)),key=lambda i:(-p[i],h[i] not in a['q'],h[i]))
   i,j=rank[:2];f=h.index(a['bf_order'][0])
   bt=a['bf_tokens']
   kind=('Pure' if t[i]==bt[i] and t[f]==bt[f] else 'Mixed') if i!=f else 'Same'
   if cap:assert kind==a['kind']
   b=f if i!=f else j
   L,R=sorted([h[i],h[b]])
   if ch not in [[L],[R]] or u+1==len(group):
    skip+=1;continue
   delayed=L if ch==[R] else R
   m=h.index(delayed)
   for lag,(_,other) in enumerate(group[u+1:],1):
    ix=other['hidden'].index(delayed)
    token=other['tokens'][ix]
    if lag==1:at1=token
    if delayed in other['chosen']:break
   else:raise ValueError((r.key,n,delayed))
   rows.append(dict(uid=r.uid,key=r.key,mode=r.mode,domain=r.domain,src=r.src,n=n,bl=bl,step=a['step'],kind=kind,A=h[i],B=h[b],top2=int(p[j]<=p[b]),right_first=int(ch==[R]),
      at1=at1,final=token,wait=lag,early=int(at1!=t[m]),changed=int(token!=t[m]),**basic(h,t,p,L,R)))
   inds.append(start+np.arange(4)[None,:]*len(pos)+np.array([pos.index(L),pos.index(R)])[:,None])
 assert off==len(v) and n==r.passes and len(rows)+skip==r.captures
 if not rows:return None
 return pd.concat([pd.DataFrame(rows),pd.concat([geom(v[np.array(inds[j:j+64])]) for j in range(0,len(rows),64)],ignore_index=True)],axis=1)
def run():
 iv=pd.read_csv(src(136,'inventory.csv'))
 assert set(iv.loc[iv.src=='H64','key'])=={j['job']['key'] for j in js.loads((H/'index.json').read_bytes())}
 with zipfile.ZipFile(Z) as z:assert set(iv.loc[iv.src=='H82','key'])=={s.split('/')[-2] for s in z.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}
 assert not iv.duplicated(['uid','mode']).any()
 print('reading',len(iv),iv.bytes.sum()/2**30,'GiB',flush=True)
 chunks=[]
 with ThreadPoolExecutor(3) as pool:
  for i,t in enumerate(pool.map(one,iv.itertuples()),1):
   if t is not None:chunks.append(t)
   if i%50==0:print('verified',i,flush=True)
 df=pd.concat(chunks,ignore_index=True)
 old=pd.read_csv(src(140,'events.csv.gz'),usecols=['key','n','kind','qa','bfpos'])
 test=df.merge(old,on=['key','n'],validate='1:1')
 assert len(test)==len(df) and test.kind_x.equals(test.kind_y) and (test.A==test.qa).all()
 assert (test.B.eq(test.bfpos)|test.kind_x.eq('Same')).all()
 save(iv,'inventory.csv');save(df,'observed.csv.gz')
 Path('inputs.json').write_text(json.dumps(refs,indent=2))
 print('done',len(df),'not applicable',iv.captures.sum()-len(df),df.groupby(['src','mode','kind']).changed.agg(['size','sum']),flush=True)
if __name__=='__main__':run()

"""Frozen H64 calibration, H82 external evaluation. CPU, streaming, no downloads."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,zipfile,hashlib,gzip,itertools
from scipy.linalg import solve
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
os.chdir(D)
P=Path.home()/'Downloads'
H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
L=[8,17,26,35]
def sha(b):return hashlib.sha256(b).hexdigest()
def save(a,n):a.to_csv(n,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':1} if n.endswith('gz') else None)
refs={}
def src(h,k,expected):
 f=D.parent/('h%d_offline'%h)/k
 assert sha(f.read_bytes())==expected
 refs[str(h)+'/'+k]=expected
 return pd.read_csv(f,low_memory=False)
iv=src(136,'inventory.csv','26f2f0735af78e755909065e2880f21109eeb462be35d283abd084b7f5aba9cd')
obs=src(112,'observations.csv.gz','e899b94ed3991f27434fced299a98875e09406dc664446e12f134c570dc7c8e4')
outcomes=src(119,'input/inventory.csv','d1d6ce243801d11eb5fa4f3faa24c0c4f92ea4fef058cc12c143f2e42bf8caf7')
checks=src(119,'input/h117_h17_checks.csv.gz','505a1caf248e3334f83333d160bf02aa10bc8dab15a2f879d085fbafac2e4f3b')
ix={r['job']['key']:r for r in js.loads((H/'index.json').read_bytes())}
assert set(ix)==set(iv[iv.src=='H64'].key)
with zipfile.ZipFile(Z) as z:assert set(iv[iv.src=='H82'].key)=={s.split('/')[-2] for s in z.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}
assert not iv.duplicated(['uid','mode']).any() and iv.key.is_unique
assert not set(iv[iv.src=='H64'].uid)&set(iv[iv.src=='H82'].uid)
def one(r):
 if r.src=='H64':
  m=ix[r.key];tr=(H/r.key/'trace.jsonl.gz').read_bytes();buf=(H/r.key/'hidden.bf16').read_bytes()
 else:
  with zipfile.ZipFile(Z) as z:
   def get(name):return z.read(U+r.key+'/'+name)
   m=js.loads(get('meta.json'));tr=get('trace.jsonl.gz');buf=get('hidden.bf16')
 assert sha(tr)==r.sha and sha(buf)==r.hidden_sha and len(buf)==r.bytes and m['layers']==L
 v=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
 prev=hashlib.sha256();off=0;rows=[];inds=[];same={}
 for bl,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),lambda p:p[1]['block']):
  vals={}
  for n,a in g:
   h=a['hidden'];t=a['tokens'];q=a['q'];ch=a['chosen'];p=a['probs'];cap=a.get('capture')
   if cap or a.get('h64_index') is not None:
    pos=cap['positions'] if cap else list(range(32));gate=int(bool(cap or a.get('gate')))
    assert off*8192==(cap['offset'] if cap else a['h64_index']*32*32768)
    bt=a['bf_tokens'];bp=a['bf_probs']
    rank=sorted(range(len(h)),key=lambda i:(-p[i],h[i] not in q,h[i]))
    i,j=rank[:2];f=h.index(a['bf_order'][0])
    assert bp[f]==max(bp)
    kind=('Pure' if t[i]==bt[i] and t[f]==bt[f] else 'Mixed') if i!=f else 'Same'
    if cap:assert kind==a['kind']
    ctx=sha(js.dumps([prev.hexdigest(),bl,sorted(vals.items()),h]))
    bfhash=sha(js.dumps([bt,bp]));ordbf=sorted(range(len(h)),key=lambda k:(-bp[k],h[k]))
    x,y=ordbf[:2]
    ids=[pos.index(h[k]) for k in (i,j,f)]
    avail=h[x] in pos and h[y] in pos
    ids+=[pos.index(h[k]) for k in (x,y)] if avail else [ids[0],ids[1]]
    inds.append(off+np.arange(4)[:,None]*len(pos)+np.array(ids))
    off+=len(pos)*4
    rows.append(dict(uid=r.uid,key=r.key,src=r.src,mode=r.mode,domain=r.domain,n=n,block=bl,step=a['step'],masks=len(h),gate=gate,
      ctx=ctx,bfhash=bfhash,kind=kind,strict=int(bt==t),qa=h[i],qb=h[j],bfpos=h[f],ta=t[i],tb=t[j],p=p[i],p2=p[j],gap=p[i]-p[j],
      bfgap=bp[i]-bp[j],err=p[i]-p[j]-(bp[i]-bp[j]),rankbf=rank.index(f)+1,distAB=abs(h[i]-h[j]),bfconf=bp[f],is_tie=int(p[i]==p[j] or bp[x]==bp[y]),
      pair_avail=int(avail),refA=h[x],refB=h[y],refgap=p[x]-p[y],refBF=bp[x]-bp[y],H82swap=int(ch!=q)))
   for j in ch:vals[j]=t[h.index(j)]
  prev.update(js.dumps([bl,sorted(vals.items())]))
 assert n==r.passes and len(rows)==r.captures and off==len(v)
 if not rows:return None
 diffs=[];refs=[]
 for lo in range(0,len(v),1024):assert ((v[lo:lo+1024]&0x7f80)!=0x7f80).all()
 for lo in range(0,len(inds),48):
  a=(v[np.array(inds[lo:lo+48])].astype('uint32')<<16).view('float32')
  norm=np.linalg.norm(a,axis=-1);assert (norm>0).all()
  a/=norm[...,None]
  diff=a[:,:,0]-a[:,:,1];diffs.append(diff)
  # BF top two in BF order, determined independently of K4/V4.
  refs.append(a[:,:,3]-a[:,:,4])
  for k,l in enumerate(L):
   for j,row in enumerate(rows[lo:lo+48]):
    row['norm'+str(l)]=float(np.linalg.norm(diff[j,k]))
    row['ratio'+str(l)]=float(np.log(norm[j,k,0]/norm[j,k,1]))
 return pd.DataFrame(rows),np.concatenate(diffs),np.concatenate(refs)
def jobs(src):
 sub=iv[iv.src==src].sort_values(['uid','mode'])
 with ThreadPoolExecutor(2) as pool:
  it=iter(sub.itertuples())
  while group:=list(itertools.islice(it,8)):
   for b in pool.map(one,group):
    if b is not None:yield b
def controls(a,l):
 return np.column_stack([np.ones(len(a)),a.gap*100,a.p,np.log1p(a.block.clip(lower=0)),a.step/32,a.masks/32,a.distAB/32,
                         a['norm'+str(l)],a['ratio'+str(l)],a.gap.eq(0)]).astype(float)
models={};directions=[]
def fit(a,X,fold,mode):
 # Predict p4(A)-p4(B), and excess over the BF gap after scalar adjustment.
 sel=(a.gate==1)&(a.fold!=fold)
 if mode!='both':sel&=a['mode']==mode
 y=a.loc[sel,'err'].to_numpy();gap=a.loc[sel,'gap'].to_numpy()
 assert len(y)>1500
 for k,l in enumerate(L):
  x=np.ascontiguousarray(X[sel,k])
  c=controls(a[sel],l)
  # Fixed penalty, no validation-set tuning. Separate unadjusted confidence readout.
  w=np.linalg.lstsq(c,y,rcond=1e-10)[0]
  xm=x.mean(0,dtype=np.float64).astype('f')
  x-=xm
  G=x.T@x
  G.flat[::len(G)+1]+=10.
  beta=solve(G,x.T@np.stack([gap-gap.mean(),y-c@w],1).astype('f'),assume_a='pos',check_finite=False)
  s=f'{fold}_{mode}_{l}'
  models[s+'_w']=w;models[s+'_beta']=beta;models[s+'_xm']=xm;models[s+'_gap']=np.array(gap.mean())
  directions.append(dict(fold=fold,mode=mode,layer=l,tasks=a.loc[sel,'uid'].nunique(),n=len(x),norm_conf=np.linalg.norm(beta[:,0]),norm_error=np.linalg.norm(beta[:,1])))
def project(a,X,ref,fold):
 out={}
 for k,l in enumerate(L):
  c=controls(a,l)
  for mode in ['both','Q','K']:
   s=f'{fold}_{mode}_{l}'
   beta=models[s+'_beta'];b=(X[:,k]-models[s+'_xm'])@beta
   out[f'{mode}_base{l}']=c@models[s+'_w']
   out[f'{mode}_dir{l}']=b[:,1]
   if mode=='both':
    out['predgap'+str(l)]=b[:,0]+float(models[s+'_gap'])
    out['refproj'+str(l)]=np.where(a.pair_avail==1,ref[:,k]@beta[:,0],np.nan)
    out['referr'+str(l)]=np.where(a.pair_avail==1,ref[:,k]@beta[:,1],np.nan)
 return pd.concat([a,pd.DataFrame(out,index=a.index)],axis=1)
exact=[];pending={}
def match(a,ref):
 for i,r in enumerate(a.itertuples()):
  key=(r.uid,r.ctx)
  if key not in pending:pending[key]=(r,ref[i].copy());continue
  t,b=pending.pop(key)
  assert t.mode!=r.mode and t.src==r.src
  if t.mode=='K':q,k,u,v=r,t,ref[i],b
  else:q,k,u,v=t,r,b,ref[i]
  same=q.bfhash==k.bfhash
  row=dict(uid=q.uid,src=q.src,ctx=q.ctx,gate=q.gate*k.gate,sameBF=int(same),available=q.pair_avail*k.pair_avail,
           Qkind=q.kind,Kkind=k.kind,Qn=q.n,Kn=k.n,Qa=q.qa,Ka=k.qa,diff=int(q.qa!=k.qa),Qgap=q.refgap,Kgap=k.refgap,
           BFgap=q.refBF,shift=q.refgap-k.refgap,tie=max(q.is_tie,k.is_tie))
  if same and row['available']:
   assert (q.refA,q.refB)==(k.refA,k.refB)
   for j,l in enumerate(L):
    row['size'+str(l)]=np.linalg.norm(u[j]-v[j])
    row['proj'+str(l)]=getattr(q,'refproj'+str(l))-getattr(k,'refproj'+str(l))
    row['errproj'+str(l)]=getattr(q,'referr'+str(l))-getattr(k,'referr'+str(l))
  exact.append(row)
def align(df):
 a=outcomes[['uid','mode','result','native','h17','clean','strict','recorded','swaps','bench']].rename(columns={'strict':'strict_grade'})
 h=checks[['uid','mode','pass_id','block','step','hidden','old','old_id','top','gap','swap','new','new_id','margin']].copy()
 h.columns=['uid','mode','n']+['h_'+v for v in h.columns[3:]]
 df=df.merge(a,on=['uid','mode'],how='left',validate='m:1').merge(h,on=['uid','mode','n'],how='left',validate='1:1')
 df=df.sort_values(['key','n'])
 ok=(df.h_block==df.block)&(df.h_step==df.step)&(df.h_hidden==df.masks)&(df.h_old==df.qa+df.block)&(df.h_old_id==df.ta)&np.isclose(df.h_top,df.p)&np.isclose(df.gap,df.h_gap)
 df['signature']=ok
 # Stop after the first edit on either path, regardless of agreement on that edit.
 df['ordinal']=df.groupby('key').cumcount()
 ok=ok & (df['src']=='H82') & (df.ordinal==df.merge(h[['uid','mode','n']].assign(hord=h.groupby(['uid','mode']).n.rank(method='first')-1),on=['uid','mode','n'],how='left').hord.to_numpy())
 past=(~ok | df.h_swap.eq(1) | df.H82swap.eq(1)).groupby(df.key).cummax()
 df['prefix']=ok & ~past.groupby(df.key).shift(fill_value=False)
 df['edit']=df.prefix & df.h_swap.eq(1)
 return df
if __name__=='__main__':
 train=list(jobs('H64'));a,X,R=[pd.concat(u,ignore_index=True) if i==0 else np.concatenate(u) for i,u in enumerate(zip(*train))]
 del train
 print('H64 verified',len(a),flush=True)
 a['fold']=a.uid.map({uid:i%5 for i,uid in enumerate(sorted(set(a.uid),key=lambda u:sha(u.encode())))})
 for fold in [-1,0,1,2,3,4]:
  for mode in ['both','Q','K']:fit(a,X,fold,mode)
  print('fitted',fold,flush=True)
 data=[]
 for fold in range(5):
  mask=a.fold.eq(fold)
  z=project(a[mask],X[mask],R[mask],fold);match(z,R[mask]);data.append(z);pending.clear()
 del X,R
 np.savez_compressed('axes.npz',**models);save(pd.DataFrame(directions),'directions.csv')
 last=''
 for i,(a,x,r) in enumerate(jobs('H82')):
  if last!=a.uid.iloc[0]:pending.clear();last=a.uid.iloc[0]
  a['fold']=-1
  z=project(a,x,r,-1);match(z,r);data.append(z)
  if i%50==0:print('H82',i,flush=True)
 df=pd.concat(data,ignore_index=True)
 v=df.merge(obs,on=['key','n'],validate='1:1',suffixes=('','_112'))
 assert len(v)==len(obs)==len(df)==82455
 for c in ['uid','mode','qa','qb','bfpos','gate','strict']:assert (v[c]==v[c+'_112']).all(),c
 assert np.array_equal(v.kind,np.array(['Same','Same','Pure','Mixed'])[v.label])
 for l in L:assert np.allclose(v['norm'+str(l)]**2,2-2*v['cos'+str(l)],atol=4e-6)
 save(df,'unlinked.csv.gz')
 save(pd.DataFrame(exact),'matched.csv')
 save(iv,'inventory.csv')
 Path('sources.json').write_bytes(js.dumps(refs))
 df=align(df);save(df,'events.csv.gz')
 print(df.groupby(['src','mode','kind'])[['signature','prefix','edit']].sum())

from common import *
from concurrent.futures import ThreadPoolExecutor
from time import time
H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
layers=[8,17,26,35]
iv=get(src(154,'inventory.csv'))
d=get(src(154,'observed.csv.gz'))
pairs=get(src(157,'pairs.csv.gz'))
allpairs=get(src(154,'pairs.csv.gz'))
keys=['key','n','L','R']
assert not d.duplicated(keys).any()
assert len(d.merge(pairs,on=keys))==718
lookup={k:g for k,g in d.groupby('key')}
def norm(a):
 a=(a.astype(np.uint32)<<16).view('f')
 a/=np.linalg.norm(a,axis=-1,keepdims=True)
 assert np.isfinite(a).all()
 return a
def one(r):
 if r.src=='H64':
  tr=(H/r.key/'trace.jsonl.gz').read_bytes();buf=(H/r.key/'hidden.bf16').read_bytes()
 else:
  with zipfile.ZipFile(Z) as z:
   tr=z.read(U+r.key+'/trace.jsonl.gz');buf=z.read(U+r.key+'/hidden.bf16')
 assert sha(tr)==r.sha and sha(buf)==r.hidden_sha
 v=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
 w=lookup.get(r.key,d.iloc[:0]);obs={a.n:a for a in w.itertuples()}
 off=0;rows=[];inds=[];past=[];prior=[];text={};pos=[];captures=0
 for bl,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),lambda p:p[1]['block']):
  latest={};written={}
  for n,a in g:
   h,t,p,ch=a['hidden'],a['tokens'],a['probs'],a['chosen']
   cap=a.get('capture')
   if cap or a.get('h64_index') is not None:
    captures+=1
    sel=cap['positions'] if cap else list(range(32))
    assert off*8192==(cap['offset'] if cap else a['h64_index']*32*32768)
    idx={j:off+i+len(sel)*np.arange(4) for i,j in enumerate(sel) if j in h}
    off+=len(sel)*4
    for j,m in idx.items():
     u=h.index(j);latest[j]=(m,n,t[u],p[u],int(j in ch))
    if n in obs:
     x=obs[n];assert x.bl==bl and [x.tokL,x.tokR]==[t[h.index(j)] for j in [x.L,x.R]]
     inds.extend([idx[x.L],idx[x.R]])
     rows.append((x.Index,len(past),len(text),text.get(x.tokL,0),text.get(x.tokR,0),sum(text.values())))
   for j in ch:
    assert j not in written
    written[j]=t[h.index(j)]
  for j in sorted(written):
   value=written[j];text[value]=text.get(value,0)+1;pos.append([bl+j,value])
   if j in latest:
    m,i,old,p0,exact=latest[j]
    assert not exact or old==value
    past.append((bl,j,i,old,value,p0,exact));prior.append(m)
 assert off==len(v) and n==r.passes and captures==r.captures and len(rows)==len(w)
 if not rows:return None
 a=np.array(rows);ids,count=a[:,0],a[:,1];n=len(rows)
 z=np.array(past);assert len(z)>0
 pb,slot,num,old,val,pr,exact=z.T
 sep=w.bl.to_numpy().repeat(2);tok=w[['tokL','tokR']].values.ravel()
 st=np.repeat(count,2);valid=st>0
 assert np.array_equal(np.searchsorted(pb,sep),st)
 qpos=sep+w[['L','R']].values.ravel()
 assert (num[np.maximum(st-1,0)][valid]<w.n.to_numpy().repeat(2)[valid]).all()
 data=dict(idx=ids,prior=count,types=a[:,2],Lcopies_text=a[:,3],Rcopies_text=a[:,4],length=a[:,5])
 def put(k,x):
  for j,s in enumerate('LR'):data[s+'_'+k]=x[j::2]
 cols=np.arange(len(pb));rel=sep[:,None]-pb.astype(int)[None,:]
 ok=rel>0;eq=tok[:,None]==val[None,:]
 hit=ok&eq
 put('copies',hit.sum(1));put('recent',np.where(hit,rel,1e8).min(1))
 put('base',hit.sum(1)/np.maximum(st,1))
 exactmask=ok&(exact[None,:]>0);last=ok&(rel<=128);ii=np.arange(len(sep))
 put('exact_n',exactmask.sum(1));put('four_n',last.sum(1))
 for l,layer in enumerate(layers):
  x=norm(v[np.asarray(inds)[:,l]]);y=norm(v[np.asarray(prior)[:,l]])
  assert np.allclose((x[::2]*x[1::2]).sum(1),w['cos'+str(layer)],atol=2e-6)
  sim=x@y.T
  sim[~ok]=-9
  j=sim.argmax(1);top=sim[ii,j];other=sim[ii^1,j]
  def add(name,v):put(name+str(layer),np.where(valid,v,np.nan))
  add('sim',top);add('other',other);add('shared',j==j[ii^1])
  add('index',j);add('pos',pb[j]+slot[j]);add('id',val[j]);add('conf',pr[j])
  add('match',val[j]==tok);add('oldmatch',old[j]==tok);add('written',exact[j])
  add('flip',val[j]!=old[j]);add('dist',qpos-pb[j]-slot[j])
  add('same',np.max(sim,axis=1,where=eq,initial=-9))
  add('different',np.max(sim,axis=1,where=~eq,initial=-9))
  for label,mask in [('direct',exactmask),('four',last)]:
   alt=np.where(mask,sim,-9);k=alt.argmax(1);u=alt[ii,k]
   add(label,u);add(label+'match',np.where(u>-9,val[k]==tok,np.nan))
  add('advantage',np.where(ok,sim-sim[ii^1],-9).max(1))
 return pd.DataFrame(data),np.array(past,dtype='f'),np.array(pos,dtype='i')
def run():
 assert set(iv.loc[iv.src=='H64','key'])=={j['job']['key'] for j in js.loads((H/'index.json').read_bytes())}
 with zipfile.ZipFile(Z) as file:assert set(iv.loc[iv.src=='H82','key'])=={s.split('/')[-2] for s in file.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}
 print('start',len(iv),len(d),len(pairs),len(allpairs),flush=True)
 start=time();frames=[];maps={};tokens={}
 with ThreadPoolExecutor(2) as pool:
  for i,t in enumerate(pool.map(one,iv.itertuples()),1):
   if t is not None:
    g,c,b=t;frames.append(g);key=iv.iloc[i-1].key;maps[key]=c;tokens[key]=b
   if i%25==0:print(i,round(time()-start,1),flush=True)
 data=pd.concat(frames,ignore_index=True).sort_values('idx')
 assert np.array_equal(data.idx,d.index)
 np.savez_compressed('links.npz',**{k:data[k].values.astype('f') for k in data})
 np.savez_compressed('memory.npz',**maps);np.savez_compressed('text.npz',**tokens)
 save(iv,'inventory.csv');save(d,'observed.csv.gz')
 save(pairs,'pairs.csv.gz')
 Path('sources.json').write_text(json.dumps(refs,indent=2))
 print('DONE',data.shape,data.prior.gt(0).sum(),sum(map(len,maps.values())),flush=True)
if __name__=='__main__':
 if '--test' in sys.argv:
  for r in [iv.iloc[0],iv[iv.src=='H64'].iloc[1],iv.loc[iv.captures.idxmax()]]:
   print(r.key,one(r)[0].shape,flush=True)
 else:run()

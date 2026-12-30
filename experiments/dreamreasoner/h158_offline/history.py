from common import *
d=get(src(157,'pairs.csv.gz'))
iv=get(src(154,'inventory.csv')).set_index('key')
a=np.load(src(157,'vectors.npy'))
raw={i:x for i,x,y,b in lines(src(157,'audit.jsonl.gz'))}
assert len(d)==len(a)==718
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
K='dream_h82a_fullbf_order_4layers_24576_v1/results/'
layers=[8,17,26,35]
out=[];times=[];centers=np.zeros((len(d),3,4,4096),np.float32)
def matrix(buf,c,pos):
 ids=c['positions'];ix=[ids.index(z) for z in pos]
 return np.frombuffer(buf,dtype='<u2',offset=c['offset'],count=c['bytes']//2).reshape(4,len(ids),4096)[:,ix,:].transpose(1,0,2)
def vectors(x):
 v=(x.astype(np.uint32)<<16).view('f')
 return v/np.linalg.norm(v,axis=-1,keepdims=True)
def before(prob):
 s=sorted(prob,reverse=True)
 return [s[0],s[1] if len(s)>1 else s[0],s[0]-s[1] if len(s)>1 else 0,sum(s)/len(s),len(s)]
with zipfile.ZipFile(Z) as z:
 for it,(key,group) in enumerate(d.groupby('key')):
  record=iv.loc[key]
  assert record.src=='H82'
  path=K+key+'/'
  tr=z.read(path+'trace.jsonl.gz')
  assert sha(tr)==record.sha
  blocks=[];caps=[];last=group.n.max()
  stream=gzip.decompress(tr).splitlines()
  for n,line in enumerate(stream[:last],1):
   x=js.loads(line);b=x['block'];h=x['hidden'];t=x['tokens'];p=x['probs']
   blocks.append((b,n,before(p)))
   c=x.get('capture')
   if c:
    ix=sorted(range(len(h)),key=lambda i:(-p[i],h[i] not in x['q'],h[i]))[:2]
    ps=[h[i] for i in ix]
    if len(ps)==2 and set(ps)<=set(c['positions']):caps.append((b,n,c,ps))
  size=max(v[2]['offset']+v[2]['bytes'] for v in caps)
  end=js.loads(stream[last-1])['capture'];size=max(size,end['offset']+end['bytes'])
  with z.open(path+'hidden.bf16') as f:buf=f.read(size)
  assert len(buf)==size
  feats=np.array([v[2] for v in blocks]);bs=np.array([v[0] for v in blocks])
  cb=np.array([v[0] for v in caps])
  vh=vectors(np.stack([matrix(buf,c,ps) for _,_,c,ps in caps]))
  centers_by_step=vh.mean(1);sim=(vh[:,0]*vh[:,1]).sum(-1)
  for index,r in group.iterrows():
   x=js.loads(stream[r.n-1]);h=x['hidden'];t=x['tokens'];p=x['probs']
   assert [h,t,p]==raw[r.id][0][:3] and x['block']==r.bl and x['step']==r.step
   assert np.array_equal(matrix(buf,x['capture'],[r.L,r.R]),a[index])
   cur=vectors(a[index]);side='A' if key==r.left_key else 'B' if key==r.right_key else 'aligned'
   result=dict(id=r.id,key=key,source=side,block=r.bl,n=r.n)
   for j,w in enumerate([1,4,0]):
    lo=r.bl-32*w if w else -32
    prev=(bs>=lo)&(bs<r.bl);sel=(cb>=lo)&(cb<r.bl)
    assert np.all(np.flatnonzero(prev)<r.n-1)
    name=['last','four','all'][j]
    result[name+'_steps']=prev.sum();result[name+'_blocks']=len(np.unique(bs[prev]))
    result[name+'_hits']=sel.sum()
    result[name+'_last_n']=int(np.flatnonzero(prev).max()+1) if prev.any() else 0
    if prev.any():
     for k,s in enumerate(['p1','p2','gap','mean','masks']):
      for agg,f1 in [('avg',np.mean),('std',np.std)]:
       result[f'{name}_p_{s}_{agg}']=f1(feats[prev,k])
    if sel.any():
     center=centers_by_step[sel].mean(0);center/=np.linalg.norm(center,axis=-1,keepdims=True)
     centers[index,j]=center
     for l,num in enumerate(layers):
      result[f'{name}_h_sim{num}']=sim[sel,l].mean()
      result[f'{name}_h_center{num}']=np.linalg.norm(centers_by_step[sel,l].mean(0))
      cp=cur[:,l]@center[l]
      result[f'{name}_h_match{num}']=cp.mean()
      result[f'{name}_h_gap{num}']=abs(cp[0]-cp[1])
   out.append(result)
  if (it+1)%100==0:print(it+1,'traces',flush=True)
q=pd.DataFrame(out).set_index('id').loc[d.id].reset_index()
save(q,'history.csv')
np.savez_compressed('history_vectors.npz',centers=centers)
Path('history_sources.json').write_text(json.dumps(refs,indent=2))
for k in ['last','four','all']:print(k,(q[k+'_hits']>0).sum(),q[k+'_steps'].min())
print(q.source.value_counts())

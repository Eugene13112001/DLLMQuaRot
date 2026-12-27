import os,sys,json,hashlib,gzip,csv,shutil,traceback,math,io,zipfile,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
O=Path(__file__).resolve().parent
H=Path(sys.argv[1]).resolve()
G=2**30
modes=['qumix_k4v4','dllm_kvq_k4v4']
def load(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,v):
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  if v:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in v for k in r)))
   w.writeheader();w.writerows(v)
def dump(name,x):(O/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
def band(n):return ['0-4K','4-8K','8-16K','16-24K'][sum(n>=k for k in (4096,8192,16384))]
def pct(a,b):return round(100*a/b,3) if b else None
def cosine(a,b):
 den=np.linalg.norm(a)*np.linalg.norm(b)
 return float(a@b/den) if den else None
def loop(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,k*3)
  if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
 return 0
for name in ['protocol.json','plan.json']:shutil.copyfile(H/name,O/name)
sig=sha(O/'protocol.json');proto=load(O/'protocol.json')
assert proto['cap']==24576 and sha(O/'plan.json')==proto['plan']
plan=load(O/'plan.json');P={x['uid']:x for x in plan if x['pilot']}
assert len(plan)==1000 and len(P)==100
stamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
names={f.name for f in H.iterdir() if f.is_dir() and not f.is_symlink()}
jobs=[dict(key=u+'_'+m,mode=m,uid=u,ds=x['ds'],split=x['split']) for u,x in P.items() for m in modes]
ready=[j for j in jobs if j['key'] in names]
dump('snapshot',dict(utc=stamp,source=str(H),protocol=sig,ready=ready,pending=[j['key'] for j in jobs if j not in ready],partial=sorted(k for k in names if k.startswith('.partial'))))
print('H66 CPU',stamp,sys.version.split()[0],np.__version__,'published',len(ready),'/200',sig)
assert ready,'No completed jobs'
seed=66001;F=64;epochs=10
versions={'A':[0],'B':[1],'C':[2],'D':[3],'E':[2,3],'F':[0,1,2,3]}
dump('config',dict(seed=seed,features=F,epochs=epochs,versions=versions,python=sys.version,numpy=np.__version__,protocol=sig))
def rng(s):return np.random.default_rng(int(hashlib.sha256((str(seed)+s).encode()).hexdigest()[:16],16))
def projection(W):
 g=rng('projection')
 return g.permutation(W),g.choice([-1.,1.],W).astype('f')
def project(v,perm,sign):
 # shape [masked,4,width]
 r=np.sqrt((v*v).mean(2,keepdims=True)+1e-8)
 z=((v/r)*sign)[:,:,perm]
 if z.shape[2]%F:z=np.pad(z,((0,0),(0,0),(0,F-z.shape[2]%F)))
 return (z.reshape(len(v),4,-1,F).sum(2)/np.sqrt(np.float32(z.shape[2]/F))).astype('f')
def readjob(j):
 d=H/j['key'];m=load(d/'meta.json');W=m['width'];L=m['layers'];N=m['checks']
 assert m['job']==j and m['protocol']==sig and m['shape']==[N,4,32,W] and L==[8,17,26,35]
 for name in ['result.json','trace.jsonl.gz']:assert sha(d/name)==m['sha'][name],name
 assert (d/'hidden.bf16').stat().st_size==N*256*W
 perm,sign=projection(W);dig=hashlib.sha256();a=[];passes=0
 with gzip.open(d/'trace.jsonl.gz','rt',encoding='utf8') as src,(d/'hidden.bf16').open('rb') as b:
  for passes,line in enumerate(src,1):
   x=json.loads(line);assert x['n']==passes
   if x['h64_index'] is None:
    assert not (x['gate'] or x['extra'])
    continue
   h=x['hidden'];q=x['q'];bp=x['bf_probs'];pr=x['probs'];k=len(q)
   assert x['h64_index']==len(a) and len(h)==len(set(h))==len(bp)==len(pr) and 0<k<len(h)
   assert set(q)<=set(h)<=set(range(32)) and np.isfinite(pr+bp).all()
   assert (x['gate'] or x['extra']) and (not x['gate'] or k==1)
   bf=sorted(sorted(h,key=lambda i:(-bp[h.index(i)],i not in q,i))[:k])
   assert bf==x['bf_rank']
   raw=b.read(W*256);dig.update(raw)
   v=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(4,32,W)
   assert np.isfinite(v).all()
   z=project(v[:,h].transpose(1,0,2),perm,sign)
   rec=dict(uid=j['uid'],mode=j['mode'],ds=j['ds'],split=j['split'],key=j['key'],idx=len(a),block=x['block'],step=x['step'],group='gate' if x['gate'] else 'extra',k=k,hidden=h,q=sorted(q),bf=bf,probs=pr)
   a.append((rec,z))
 assert passes==m['passes'] and len(a)==N and dig.hexdigest()==m['sha']['hidden.bf16']
 return m,a
M={};errors=[];events=[];feats=[];width=None
for i,j in enumerate(ready,1):
 try:
  m,a=readjob(j)
  if width is None:width=m['width']
  assert width==m['width']
 except Exception:
  errors.append(dict(**j,error=traceback.format_exc()));print('INVALID',j['key'],errors[-1]['error'][-300:]);continue
 M[j['key']]=m
 for e,z in a:events.append(e);feats.append(z)
 print('Verified',i,'/',len(ready),j['key'],'states',len(a),'total',len(events))
dump('verified_meta',M);dump('errors',errors)
assert events,'No valid states, see errors.json'
N=len(events);Z=np.concatenate(feats);del feats
with gzip.open(O/'events.jsonl.gz','wt') as f:
 for e in events:f.write(json.dumps(e)+'\n')
lens=np.array([len(e['hidden']) for e in events]);starts=np.r_[0,lens.cumsum()[:-1]]
owner=np.repeat(np.arange(N),lens)
P0=np.concatenate([e['probs'] for e in events]).astype('f')
chosen=np.array([h in e['q'] for e in events for h in e['hidden']],dtype='f')
Y=np.array([(h in e['bf'])/e['k'] for e in events for h in e['hidden']],dtype='f')
gap=np.maximum.reduceat(P0,starts)[owner]-P0
base=-np.minimum(gap*100,30)+chosen*.25
aux=np.stack([P0,np.minimum(gap*50,3),chosen,lens[owner]/32],1).astype('f')
uid,mode,split,group,keys=[np.array([e[k] for e in events]) for k in ['uid','mode','split','group','key']]
train=split=='train';val=split=='val'
folds={};ids=sorted(set(uid[train]));K=min(5,len(ids))
assert K>=2 and all(len(set(uid[train&(mode==m)]))>=2 for m in modes),'Need >=2 training tasks per quantizer'
for i,u in enumerate(sorted(ids,key=lambda x:hashlib.sha256(('H66'+x).encode()).digest())):folds[str(u)]=i%K
fold=np.array([folds.get(u,-1) for u in uid])
dump('folds',folds)
print('Folds',K,'train tasks',len(ids),'val tasks',len(set(uid[val])),'states',N,'gate',sum(group=='gate'),'extra',sum(group=='extra'))
def positions(ii):
 n=lens[ii];off=np.r_[0,n.cumsum()[:-1]]
 return np.repeat(starts[ii]-off,n)+np.arange(n.sum()),off,np.repeat(np.arange(len(ii)),n)
def fit(X,ii,file):
 g=rng(file[1:]) if not file.startswith('CTL') else rng(file[3:]);dim=X.shape[1];shuffle_rng=rng(file.split('_',1)[1]+'shuffle')
 counts=Counter(keys[ii]);nj=Counter(str(uid[i]) for i in [ii[j] for j in np.unique(keys[ii],return_index=True)[1]])
 # equal total weight per task, then per available quantizer
 weights=np.array([1/(counts[keys[i]]*nj[uid[i]]) for i in ii],dtype='f')
 weights/=weights.mean()
 w=g.normal(0,1/np.sqrt(dim),(dim,32)).astype('f');b=np.zeros(32,'f');v=np.zeros(32,'f')
 pars=[w,b,v];mom=[np.zeros_like(p) for p in pars];sq=[np.zeros_like(p) for p in pars];t=0
 for epoch in range(epochs):
  loss=0.;shuffle=shuffle_rng.permutation(len(ii))
  for j in range(0,len(ii),128):
   sub=shuffle[j:j+128];ix=ii[sub];p,st,own=positions(ix)
   x=X[p];hidden=np.tanh(x@w+b);logits=base[p]+hidden@v
   prob=np.exp(logits-np.maximum.reduceat(logits,st)[own])
   prob/=np.add.reduceat(prob,st)[own]
   loss-=float((weights[sub][own]*Y[p])@np.log(prob+1e-30))
   grad=(prob-Y[p])*weights[sub][own]/len(ix)
   dh=grad[:,None]*v*(1-hidden**2)
   t+=1
   for r,(par,gr) in enumerate(zip(pars,[x.T@dh+1e-4*w,dh.sum(0),hidden.T@grad+1e-4*v])):
    mom[r]*=.9;mom[r]+=.1*gr;sq[r]*=.999;sq[r]+=.001*gr**2
    par-=.002*(mom[r]/(1-.9**t))/(np.sqrt(sq[r]/(1-.999**t))+1e-8)
  assert np.isfinite(loss)
  history.append(dict(model=file,epoch=epoch+1,loss=loss/len(ii)))
 perm,sign=projection(width)
 path=O/(file+'.npz')
 np.savez_compressed(path,w=w,b=b,v=v,perm=perm,sign=sign,layers=ls,layer_ids=np.array([8,17,26,35])[ls],protocol=sig,train_uid=np.unique(uid[ii]),train_keys=np.unique(keys[ii]),features=F)
 with np.load(path,allow_pickle=False) as data:
  for name,par in zip(['w','b','v'],pars):assert np.array_equal(data[name],par)
 return w,b,v
def predict(X,ii,pars):
 w,b,v=pars
 for j in range(0,len(ii),256):
  ix=ii[j:j+256];p,st,_=positions(ix)
  y=base[p]+np.tanh(X[p]@w+b)@v
  assert np.isfinite(y).all()
  for i,s,n in zip(ix,st,lens[ix]):
   e=events[i];pr=y[s:s+n];h=e['hidden']
   top=sorted(sorted(h,key=lambda a:(-float(pr[h.index(a)]),a not in e['q'],a))[:e['k']])
   yield int(i),top
def stats(a):
 n=len(a);baseok=sum(t['before'] for t in a);ok=sum(t['after'] for t in a)
 fixed=sum(t['after'] and not t['before'] for t in a);spoiled=sum(t['before'] and not t['after'] for t in a)
 by=defaultdict(list)
 for r in a:by[r['uid']].append(r['after']-r['before'])
 delta=np.array([np.mean(by[u]) for u in sorted(by)])
 z=dict(tasks=len(by),n=n,base_pct=pct(baseok,n),model_pct=pct(ok,n),fixed=fixed,spoiled=spoiled,net=ok-baseok,delta_pp=pct(ok-baseok,n),macro_pp=round(100*delta.mean(),4),changed=sum(t['changed'] for t in a))
 if len(delta)>=10:
  lo,hi=np.percentile(rng('bootstrap').choice(delta,(3000,len(delta))).mean(1)*100,[2.5,97.5])
  z.update(lo=round(lo,4),hi=round(hi,4))
 return z
history=[];summary=[];perid=[];domains=[];catalog=[]
def evaluate(variant,source,ls,X):
 src=(mode==source) if source!='both' else np.ones(N,bool)
 records=[]
 for foldid in list(range(K))+[-1]:
  tr=np.flatnonzero(train&src&(fold!=foldid))
  te=np.flatnonzero(fold==foldid)
  assert len(tr) and not set(uid[tr])&set(uid[te])
  file=variant+'_'+source+'_'+('fold'+str(foldid) if foldid>=0 else 'final')
  pars=fit(X,tr,file)
  catalog.append(dict(model=file,train_events=len(tr),test_events=len(te),n_params=sum(p.size for p in pars),train_ids=len(set(uid[tr])),test_ids=len(set(uid[te])),sha256=sha(O/(file+'.npz'))))
  for i,top in predict(X,te,pars):
   e=events[i]
   rec=dict(variant=variant,source=source,target=e['mode'],part='oof' if foldid>=0 else 'val',group=e['group'],uid=e['uid'],ds=e['ds'],fold=foldid,event=i,before=int(e['q']==e['bf']),after=int(top==e['bf']),changed=int(top!=e['q']),prediction=top)
   stream.write(json.dumps(rec)+'\n');records.append(rec)
 assert sorted(t['event'] for t in records)==list(range(N))
 for key,rs in grouped(records,['variant','source','target','part','group']):
  z=stats(rs);summary.append(dict(**key,**z))
  if key['part']=='oof' and key['group']=='gate':
   print(variant,source,'->',key['target'],'OOF gate',z['n'],'base',z['base_pct'],'model',z['model_pct'],'fixed',z['fixed'],'spoiled',z['spoiled'],'macro pp',z['macro_pp'])
  for u,sub in grouped(rs,['uid','ds']):perid.append(dict(**key,**u,**stats(sub)))
  for ds,sub in grouped(rs,['ds']):domains.append(dict(**key,**ds,**stats(sub)))
 stream.flush()
 for name,res in [('summary',summary),('per_id',perid),('domains',domains),('models',catalog),('loss',history)]:save(name,res)
def grouped(a,fields):
 d=defaultdict(list)
 for r in a:d[tuple(r[k] for k in fields)].append(r)
 for key,v in sorted(d.items()):yield dict(zip(fields,key)),v
dump('method',dict(primary='OOF gate, exact BF16 equal-cardinality set match. Extra multi-position checks scored separately. All saved states used for training by split.',features='Per position per layer RMS normalization, fixed signed permutation and sum into 64 bins per layer scaled by sqrt(ceil(width/64)). Aux: probability, min(gap*50,3), native choice flag, masked count/32.',head='tanh 32 shared per position. Score = -min(100*gap,30)+0.25*native_flag + tanh(X@w+b)@v. Softmax CE uniform over BF top-k. Adam 0.002, L2 0.0001 on w,v. No BF input.',splits='Shared task folds on train only. Fold models exclude test UID across both quantizers. Final fits all train only. Validation never fitted. CTL has aux only. Shared shuffle seed across variants per source and fold.',metrics='Fixed/spoiled wrt native on frozen states. Macro mean task delta, exploratory task bootstrap 3000 if >=10 tasks, no multiplicity correction. Top-k changes outside gate are diagnostics only. No answer accuracy or timing claims.',storage='Raw hidden states remain at source. events.jsonl.gz line index 0-based joins predictions. Model layer indices zero-based into saved layers.'))
with gzip.open(O/'predictions.jsonl.gz','wt',compresslevel=2) as stream:
 for variant,ls in dict(versions,CTL=[]).items():
  X=np.concatenate([aux]+[Z[:,l,:] for l in ls],axis=1)
  for source in [*modes,'both']:evaluate(variant,source,ls,X)
assert len(catalog)==7*3*(K+1)
print('Saved models',len(catalog),'final',21,'paired task folds',K,'invalid jobs',len(errors))
print('Frozen BF16 rank agreement only. Validation results in summary.csv.')


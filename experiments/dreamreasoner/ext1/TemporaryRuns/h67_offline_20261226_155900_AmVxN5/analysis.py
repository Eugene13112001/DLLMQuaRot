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
print('H67 CPU',stamp,sys.version.split()[0],np.__version__,'published',len(ready),'/200',sig)
assert ready,'No completed jobs'
import torch,tempfile
torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float32)
seed=67001;epochs=10;batch=128
versions={'CTL':([],[32]),'A':([0],[]),'B':([1],[]),'C':([2],[]),'D':([3],[]),'E':([2],[64]),'F':([2],[256,64]),'G':([2],[64])}
dump('config',dict(seed=seed,epochs=epochs,batch=batch,versions=versions,python=sys.version,torch=torch.__version__,numpy=np.__version__,protocol=sig))
def rng(s):return np.random.default_rng(int(hashlib.sha256((str(seed)+s).encode()).hexdigest()[:16],16))
tmp=[tempfile.TemporaryFile(dir=O) for _ in range(4)]
def readjob(j):
 d=H/j['key'];m=load(d/'meta.json');W=m['width'];L=m['layers'];N=m['checks']
 assert m['job']==j and m['protocol']==sig and m['shape']==[N,4,32,W] and L==[8,17,26,35]
 for name in ['result.json','trace.jsonl.gz']:assert sha(d/name)==m['sha'][name],name
 assert (d/'hidden.bf16').stat().st_size==N*256*W
 dig=hashlib.sha256();a=[];passes=0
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
   z=np.frombuffer(raw,'<i2').reshape(4,32,W)
   for l,f in enumerate(tmp):f.write(z[l,h,:].tobytes())
   rec=dict(uid=j['uid'],mode=j['mode'],ds=j['ds'],split=j['split'],key=j['key'],idx=len(a),block=x['block'],step=x['step'],group='gate' if x['gate'] else 'extra',k=k,hidden=h,q=sorted(q),bf=bf,probs=pr)
   a.append(rec)
 assert passes==m['passes'] and len(a)==N and dig.hexdigest()==m['sha']['hidden.bf16']
 return m,a
M={};errors=[];events=[];feats=[];width=None
for i,j in enumerate(ready,1):
 offset=tmp[0].tell()
 assert shutil.disk_usage(O).free>4*G+(H/j['key']/'hidden.bf16').stat().st_size if (H/j['key']/'hidden.bf16').exists() else True
 try:
  m,a=readjob(j)
  if width is None:width=m['width']
  assert width==m['width']
 except Exception:
  for f in tmp:f.seek(offset);f.truncate()
  errors.append(dict(**j,error=traceback.format_exc()));print('INVALID',j['key'],errors[-1]['error'][-300:]);continue
 M[j['key']]=m
 events.extend(a)
 print('Verified',i,'/',len(ready),j['key'],'states',len(a),'total',len(events))
dump('verified_meta',M);dump('errors',errors)
assert events,'No valid states, see errors.json'
N=len(events);Z=[];ks=np.array([e['k'] for e in events])
for f in tmp:
 f.flush();assert f.tell()==2*width*sum(len(e['hidden']) for e in events)
 Z.append(np.memmap(f,mode='r',dtype='<i2',shape=(f.tell()//(2*width),width)))
print('Full width',width,'CPU threads',torch.get_num_threads(),'scratch GiB',sum(x.nbytes for x in Z)/G)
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
from torch import nn
def inputs(ii):
 p,st,own=positions(ii)
 x=torch.from_numpy(aux[p])
 if variant!='CTL':
  z=torch.from_numpy(np.asarray(Z[ls[0]][p])).view(torch.bfloat16).float()
  z=z*torch.rsqrt(z.square().mean(1,keepdim=True)+1e-8)
  if variant=='G':
   ref=z.new_zeros(len(ii),width)
   ref.index_add_(0,torch.from_numpy(own),z*torch.from_numpy(chosen[p])[:,None])
   z=z-(ref/torch.from_numpy(ks[ii]).float()[:,None])[own]
  x=torch.cat([x,z],1)
 return x,p,st,own
def score(net,ii):
 x,p,st,own=inputs(ii)
 logits=net(x).flatten()+torch.from_numpy(base[p])
 dense=logits.new_full((len(ii),32),-1e8)
 cols=np.arange(len(p))-st[own]
 dense[own,cols]=logits
 ce=-torch.log_softmax(dense,1)[own,cols]*torch.from_numpy(Y[p])
 return ce.new_zeros(len(ii)).index_add_(0,torch.from_numpy(own),ce),logits,p,st
def fit(X,ii,file,test):
 g=rng(file.split('_',1)[1]+'shuffle')
 ts=int(rng(file).integers(1,2**31));torch.manual_seed(ts)
 dim=4+(width if ls else 0);dims=[dim]+versions[variant][1]+[1];mods=[]
 for i,(a,b) in enumerate(zip(dims,dims[1:])):
  if i:mods.append(nn.GELU())
  mods.append(nn.Linear(a,b,bias=b!=1))
 net=nn.Sequential(*mods).cpu()
 nn.init.zeros_(mods[-1].weight)
 opt=torch.optim.AdamW(net.parameters(),lr=0.0002 if ls else .002,weight_decay=.01)
 counts=Counter(keys[ii]);nj=Counter(u for u,k in set(zip(uid[ii],keys[ii])))
 weights=np.array([1/(counts[keys[i]]*nj[uid[i]]) for i in ii],dtype='f')
 weights/=weights.mean()
 for epoch in range(epochs):
  loss=0.;shuffle=g.permutation(len(ii))
  for j in range(0,len(ii),batch):
   sub=shuffle[j:j+batch];ix=ii[sub]
   opt.zero_grad(set_to_none=True)
   ce,_,_,_=score(net,ix)
   l=(ce*torch.from_numpy(weights[sub])).mean()
   l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
   loss+=float(l.detach())*len(ix)
  rec=dict(model=file,epoch=epoch+1,weighted_train_ce=loss/len(ii))
  with torch.no_grad():
   for part,indices in [('train',ii),('held',test)]:
    for m in modes:
     subset=indices[(mode[indices]==m)&(group[indices]=='gate')]
     if not len(subset):continue
     value=hits=0
     for j in range(0,len(subset),batch):
      ix=subset[j:j+batch]
      ce,logits,p,st=score(net,ix);value+=float(ce.sum())
      arr=logits.numpy()
      for i,s,n in zip(ix,st,lens[ix]):
       hits+=int(Y[p[s+int(arr[s:s+n].argmax())]]==1)
     rec[part+'_'+m+'_gate_ce']=value/len(subset)
     rec[part+'_'+m+'_gate_acc']=hits/len(subset)
  history.append(rec)
  save('loss',history)
  if epoch in [0,epochs-1]:print(file,'epoch',epoch+1,'train CE',round(loss/len(ii),5),flush=True)
 path=O/(file+'.npz')
 state={k:v.detach().numpy() for k,v in net.state_dict().items()}
 np.savez(path,**state,dims=dims,layer_ids=np.array([8,17,26,35],int)[np.asarray(ls,int)],variant=variant,protocol=sig,seed=ts,train_uid=np.unique(uid[ii]),train_keys=np.unique(keys[ii]))
 with np.load(path,allow_pickle=False) as data:
  for name,par in state.items():assert np.isfinite(par).all() and np.array_equal(data[name],par)
 return net
@torch.no_grad()
def predict(X,ii,net):
 for j in range(0,len(ii),batch):
  ix=ii[j:j+batch];_,logits,p,st=score(net,ix)
  y=logits.numpy();assert np.isfinite(y).all()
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
  pars=fit(X,tr,file,te)
  catalog.append(dict(model=file,train_events=len(tr),test_events=len(te),n_params=sum(p.numel() for p in pars.parameters()),train_ids=len(set(uid[tr])),test_ids=len(set(uid[te])),sha256=sha(O/(file+'.npz'))))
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
dump('method',dict(primary='OOF gate, exact BF16 equal-cardinality set match. Extra multi-position checks scored separately. All saved states used for training by split.',features='Full RMS normalized hidden vector (eps=1e-8), G subtracts mean normalized vector of native selection. Aux first: probability, min(gap*50,3), native flag, masked count/32.',head='Sequential Linear with GELU between layers, no final bias. Score -min(100*gap,30)+0.25*native_flag+net. CE uniform BF top-k. AdamW wd=.01 clip=1 lr=.0002 (CTL .002), train task weights equal, gate epoch metrics unweighted. Final epoch fixed. No BF input.',splits='Shared task folds on train only. Fold models exclude test UID across both quantizers. Final fits all train only. Validation never fitted. CTL has aux only. Shared shuffle seed across variants per source and fold.',metrics='Fixed/spoiled wrt native on frozen states. Macro mean task delta, exploratory task bootstrap 3000 if >=10 tasks, no multiplicity correction. Top-k changes outside gate are diagnostics only. No answer accuracy or timing claims.',storage='Raw hidden states remain at source. events.jsonl.gz line index 0-based joins predictions. NPZ layer_ids are actual decoder layer numbers.'))
with gzip.open(O/'predictions.jsonl.gz','wt',compresslevel=2) as stream:
 for variant,(ls,_) in versions.items():
  X=None
  for source in [*modes,'both']:evaluate(variant,source,ls,X)
assert len(catalog)==8*3*(K+1)
print('Saved models',len(catalog),'final',24,'paired task folds',K,'invalid jobs',len(errors))
print('Frozen BF16 rank agreement only. Validation results in summary.csv.')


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
print('H65 CPU',stamp,sys.version.split()[0],np.__version__,'published',len(ready),'/200',sig)
def audit(j):
 d=H/j['key'];m=load(d/'meta.json');N=m['checks'];W=m['width'];L=m['layers']
 assert m['job']==j and m['protocol']==sig and m['shape']==[N,4,32,W] and len(set(L))==4 and W>0
 b=d/'hidden.bf16';t=d/'trace.jsonl.gz';r=d/'result.json'
 assert b.stat().st_size==N*4*32*W*2
 for f in [t,r]:assert sha(f)==m['sha'][f.name],f.name
 res=load(r);length=res['length'];assert len(res['token_ids'])==length<=24576
 size=sum((d/f).stat().st_size for f in ['meta.json','hidden.bf16','trace.jsonl.gz','result.json'])
 a=[];c=Counter();digest=hashlib.sha256();sums=defaultdict(lambda:np.zeros((4,W),np.float64))
 passes=0
 with gzip.open(t,'rt',encoding='utf8') as src,b.open('rb') as f:
  for passes,line in enumerate(src,1):
   x=json.loads(line);h=x['hidden'];q=x['q'];pr=x['probs'];k=len(q)
   assert passes==x['n'] and len(set(h))==len(h)==len(pr) and set(q)<=set(h)<=set(range(32)) and k>0
   gap=max(pr)-sorted(pr)[-2] if len(h)>1 else None
   gate=x['block']>=32 and k==1 and len(h)>1 and max(pr)<=.60 and gap<=.02
   assert gate==x['gate'] and (x['h64_index'] is not None)==(gate or x['extra'])
   if x['h64_index'] is None:continue
   assert x['h64_index']==len(a)
   bp=x['bf_probs'];bt=x['bf_tokens'];order=x['bf_order']
   assert len(bp)==len(bt)==len(h) and order==sorted(h,key=lambda i:(-bp[h.index(i)],i not in q,i))
   assert sorted(order[:k])==x['bf_rank'] and np.isfinite(pr+bp).all()
   raw=f.read(256*W);assert len(raw)==256*W
   digest.update(raw)
   v=(np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(4,32,W)
   assert np.isfinite(v).all()
   group='gate' if gate else 'extra'
   flip=int(set(q)!=set(order[:k]));i=h.index(order[0]);y=h.index(q[0])
   matched=all(x['tokens'][h.index(p)]==bt[h.index(p)] for p in set(q)|set(order[:k]))
   c[group]+=1;c[group+'_flip']+=flip
   if gate and flip and matched:c['strict']+=1
   top=np.argmax(pr);second=sorted(range(len(h)),key=lambda z:(-pr[z],h[z]!=q[0],h[z]))[1]
   z=dict(**j,index=len(a),n=passes,block=x['block'],step=x['step'],block_band=band(max(0,x['block'])),group=group,extra=int(x['extra']),hidden=len(h),take=k,confidence=max(pr),gap=gap,entropy=float(np.mean(x['entropy'])),q=' '.join(map(str,q)),bf=' '.join(map(str,x['bf_rank'])),flip=flip,native_diff=int(set(x['bf_native'])!=set(q)),same_tokens=int(matched),bf_qrank=order.index(q[0])+1 if k==1 else None,bf_advantage=bp[i]-bp[y] if k==1 else None)
   masked=v[:,h,:];means=masked.mean(1,dtype=np.float64)
   sums[group]+=means
   rms=np.sqrt(np.einsum('ijk,ijk->i',masked,masked,dtype=np.float64)/(len(h)*W))
   for l,layer in enumerate(L):
    z['rms_'+str(layer)]=float(rms[l])
    z['adjcos_'+str(layer)]=cosine(means[l-1],means[l]) if l else None
    z['paircos_'+str(layer)]=cosine(v[l,q[0]],v[l,h[second]]) if gate else None
   a.append(z)
 assert digest.hexdigest()==m['sha'][b.name] and len(a)==N and passes==m['passes']
 row=dict(**j,length=length,length_band=band(length),limit=int(length==24576),terminal_period=loop(res['token_ids']),passes=passes,checks=N,gate=c['gate'],gate_flip=c['gate_flip'],strict=c['strict'],extra=c['extra'],extra_flip=c['extra_flip'],bytes=size,hidden_bytes=b.stat().st_size,seconds=m.get('seconds'),layers=str(L),width=W)
 return row,a,m,{g:sums[g]/c[g] for g in sums}
rows=[];events=[];errors=[];meta={};vectors={};layout=None
for num,j in enumerate(ready,1):
 try:
  row,ev,m,vec=audit(j)
  if layout is None:layout=(m['layers'],m['width'])
  assert layout==(m['layers'],m['width'])
  rows.append(row);events.extend(ev);meta[j['key']]=m
  for g,v in vec.items():vectors[j['key']+'_'+g]=v
 except Exception:
  errors.append(dict(**j,error=traceback.format_exc()));print('INVALID',j['key'],errors[-1]['error'][-300:])
 if num%5==0 or num==len(ready):print('Scanned',num,'/',len(ready),'valid',len(rows),'states',len(events),'issues',len(errors))
save('generations',rows);dump('errors',errors);dump('verified_meta',meta)
np.savez_compressed(O/'task_centroids.npz',**vectors)
with gzip.open(O/'events.csv.gz','wt',encoding='utf8',newline='') as f:
 if events:
  w=csv.DictWriter(f,fieldnames=events[0]);w.writeheader();w.writerows(events)
def grouped(a,keys):
 d=defaultdict(list)
 for r in a:d[tuple(r[k] for k in keys)].append(r)
 for key,v in sorted(d.items()):yield dict(zip(keys,key)),v
summary=[];contrib=[]
for fields in [('mode',),('mode','ds'),('mode','split'),('mode','ds','split'),('mode','length_band')]:
 for key,a in grouped(rows,fields):
  def total(k):return sum(r[k] for r in a)
  n=len(a);g=total('gate');y=total('gate_flip');x=total('extra')
  s=dict(**key,n=n,mean_length=round(total('length')/n,1),median_length=float(np.median([r['length'] for r in a])),terminal=sum(bool(r['terminal_period']) for r in a),limit=total('limit'),passes=total('passes'),checks=g+x,gate=g,flip=y,keep=g-y,flip_pct=pct(y,g),strict=total('strict'),extra=x,extra_flip=total('extra_flip'),extra_pct=pct(total('extra_flip'),x),GiB=round(total('bytes')/G,4))
  summary.append(s)
  if len(fields)==1:
   print('\n',key['mode'],s)
   for field in ['checks','gate','gate_flip']:
    vals=np.array([r[field] for r in a],float);den=float(vals.sum())
    longest=sorted(a,key=lambda r:-r['length'])[:10]
    rec=dict(**key,field=field,n=n,top10_pct=pct(float(np.sort(vals)[-10:].sum()),den),longest10_pct=pct(sum(r[field] for r in longest),den),effective_tasks=round(den**2/float(vals@vals),2) if den else None)
    contrib.append(rec);print(rec)
  elif len(fields)==2:print(key,'n',n,'states',g+x,'gate',g,'flip',y,'%',pct(y,g))
save('summary',summary);save('concentration',contrib)
rates=[];layers=[]
for fields in [('mode','group'),('mode','group','block_band'),('mode','group','ds'),('mode','group','split'),('mode','group','flip')]:
 for key,a in grouped(events,fields):
  z=dict(**key,checks=len(a),tasks=len(set(r['uid'] for r in a)),changes=sum(r['flip'] for r in a),native_diff=sum(r['native_diff'] for r in a))
  z['change_pct']=pct(z['changes'],len(a))
  for col in ['confidence','gap','hidden','entropy','take']:
   t=[r[col] for r in a if r[col]!=None]
   if t:z[col+'_mean']=float(np.mean(t))
  rates.append(z)
  if 'block_band' in key and key['group']=='gate':print(key,len(a),'flip %',z['change_pct'])
  for l in layout[0]:
   w=dict(**key,layer=l,n=len(a))
   for metric in ['rms','adjcos','paircos']:
    t=[r[metric+'_'+str(l)] for r in a if r[metric+'_'+str(l)] is not None]
    if t:
     w[metric+'_mean']=float(np.mean(t))
     for p,v in zip([10,50,90],np.percentile(t,[10,50,90])):w[metric+'_p'+str(p)]=float(v)
   layers.append(w)
   if len(fields)==2 and key['group']=='gate':print('Layer',l,'RMS',round(w['rms_mean'],4),'candidate cos',round(w['paircos_mean'],4),'adjacent saved layer cos',w.get('adjcos_mean'))
save('rates',rates);save('layers',layers)
pairs=[];paired=[]
for key,a in grouped(rows,['uid','ds','split']):
 if len(a)!=2:continue
 q,k=sorted(a,key=lambda r:modes.index(r['mode']))
 z=dict(**key)
 for prefix,r in [('Q',q),('K',k)]:
  for field in ['length','gate','gate_flip','checks']:z[prefix+'_'+field]=r[field]
  z[prefix+'_pct']=pct(r['gate_flip'],r['gate'])
 if q['gate'] and k['gate']:
  z['diff_pp']=100*(q['gate_flip']/q['gate']-k['gate_flip']/k['gate'])
  for l,layer in enumerate(layout[0]):z['cos_'+str(layer)]=cosine(vectors[q['key']+'_gate'][l],vectors[k['key']+'_gate'][l])
 pairs.append(z)
save('pairs',pairs);rng=np.random.default_rng(65001)
print('\nComplete pairs',len(pairs),'/100')
for fields in [(),('ds',),('split',)]:
 for key,a in grouped(pairs,fields):
  v=[r for r in a if 'diff_pp' in r]
  if not v:continue
  t=np.array([r['diff_pp'] for r in v])
  z=dict(**key,n=len(v),mean_Q_minus_K_pp=float(t.mean()))
  if len(t)>=10:
   z['lo'],z['hi']=np.percentile(rng.choice(t,(10000,len(t))).mean(1),[2.5,97.5])
  for l in layout[0]:
   cs=[r['cos_'+str(l)] for r in v if r['cos_'+str(l)] is not None]
   if cs:z['cos_'+str(l)]=float(np.mean(cs))
  paired.append(z);print('Paired',z)
save('paired_summary',paired)
free=shutil.disk_usage(H).free/G
print('\n/data free GiB',round(free,2),'available after 20 GiB reserve',round(free-20,2))
forecast=[]
for N in [100,250,500,1000]:
 target=Counter((x['ds'],mode) for x in plan for mode in modes if int(x['uid'][len(x['ds']):])<round(N*{'math':.2,'omni':.3,'code':.5}[x['ds']]))
 est=stress=0;unknown=[];small=[]
 for (ds,mode),count in sorted(target.items()):
  a=[r['bytes']/G for r in rows if r['ds']==ds and r['mode']==mode]
  left=count-len(a)
  if not a:unknown.append([ds,mode]);continue
  if len(a)<5:small.append([ds,mode])
  est+=left*float(np.mean(a));stress+=left*float(np.percentile(a,90))
 z=dict(tasks=N,remaining=N*2-len(rows),missing_groups=unknown,small_groups=small,additional_GiB=None if unknown else round(est,2),total_GiB=None if unknown else round(est+sum(r['bytes'] for r in rows)/G,2),stress_additional_GiB=None if unknown else round(stress,2),margin_after_reserve=None if unknown else round(free-20-est,2))
 forecast.append(z);print('Disk',z)
dump('disk',forecast)
print('Verified',len(rows),'invalid',len(errors),'not published at snapshot',200-len(ready))
print('Same-state BF16 rank disagreements only. No training, no accuracy claims.')
(O/'methods.txt').write_text("""H65. CPU. One published directory per job at listing, no partial files. No raw states copied.
gate: one native choice, at least two hidden, block>=32, confidence<=.60, gap<=.02.
extra: sampled outside gate, includes multi-position steps. flip: selected set differs from equal-size BF rank. Native BF decision reported separately.
strict: gate flip with unchanged token predictions at both candidate positions. Ties favor native choice.
Band edges 4096/8192/16384 inclusive on right-hand group. Block start is a proxy for progress.
terminal_period: exact repeated suffix, period <=256, >=3 repeats covering >=64 tokens. Diagnostic only.
RMS across masked positions and coordinates. Paircos compares native choice with highest other confidence on gate.
Adjcos compares masked means across consecutive saved layers. Per-task centroids average masked means over checks.
Paired cosine compares task centroids, not matched states. Differences Q minus K are unweighted per task, both gates present.
Bootstrap by paired task, seed 65001, 10000 draws at n>=10. Exploratory, no correction. Validation is descriptive only.
Top10 by count vs longest 10 per mode. Effective tasks = inverse sum squared shares, not independent samples.
Disk estimates use observed means by dataset and quantizer, stress uses empirical p90 per group, not a bound.
Temporary directories, allocation overhead, future disk activity and unfinished-job length bias may affect estimates.
""",encoding='utf8')

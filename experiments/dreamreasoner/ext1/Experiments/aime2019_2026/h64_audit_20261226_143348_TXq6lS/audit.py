import csv,json,sys,hashlib,base64,zlib,re,unicodedata,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
H,U,D=map(Path,sys.argv[1:])
O=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)
tags=json.loads(zlib.decompress(base64.b64decode(b"""
eNq1Xdly47oR/RXXPKYyKexLfiWVSsk2PVYythVJc5e6df89skiIWLrRDWqShxuPRFIgtl5On4M/vjx9PE//et6dd/86H3f7
96/i839fP14+/9Dx6xSj3Ckvnx9fdjEq+7fD7vjfH9P5b/8+fbx/+fvDH1/c5b//+PJ8+vHlrw9f3nbn1y//vPzhr59+O+4O
r6frB/H6wfX7y78Ox4/H3eP++/68n+bvpZyfc2nJw+l8/PF0/nG8fHX55vkwX6DmR+7e5o+zZ0tz/ep8nNLD7PWDx/377vj7
w2naHZ+uPws8/dvlpuffP//avx2+T2/T+3l33l/e7fochzVque160fyuj8cf5+nh5eP4NH1e8PTxPt+x/2V62H3/9nHcn1/f
qp+8dZcMvAZfr5278vnl9LB7f3447d/233fH69XzIGQ9owTaq/tf9s/T9QmXpl6G9Aj0weWT08fxvH//tjxuHqTuu11/m+pY
pagHXUb98t+X7x+/rs99uPTX0+u1NcUPlG3UxJg1Nyzjtz+/7U7/mX+c6tt2FJunBvYUvM0CtYzsYfn0uH9axlyL8pv5ej33
4l9Oh+lpv/uO9LXW69K7/tvUa1NbaAYDc+HSovR+2mctOv/68XD42L+fp+PybWCM7/XCSF4IjMV8r1HsLn7dnT7nzXzb3B9A
TxlT9uf1M4uuILBhn71x24dM3knZlmFCOSSG7IXbpRbeJ69fkYtq+u1wufh0ed+Hyz5++uwReD+yGpoRUCfUy6JYBNawR+h2
HzSdrE39eP2XaxZs1dCXl3M+X4sxsQEbfhuxoW6Xwq2nnMB247Vb1x93qmPlqE3T2W1rBWuLg8Y4N2xSQF1V2K3FKjPWgpS6
GbbOq7Q/ep0Pu+u1ywNNtrqQRl7+//3H2+N0fDi/Th/H9GJ22QKzd/XdhxXTWsq0vb19Tu3zpdlPJ+onY7NX5x7MYlnbldKs
r9dLS6bT+bKAz6/V1JY3s1q1i+UrSGWaCTF/brEVI5XDZ39qcenrVQ0OTa/gmww+xOXozGb0+qcWtDPQ7DZSI4PR9iu+jtPb
t40Gfk+1Hkj1GGBGLVYbeFygByUZxHZGzQ617Czr+QqdLyHEfU7GE23JfJXv7yHL8F9esBqPbCLRFhRtabGfLeaV78z3vSS5
2OSq7fNXZvCnslZaph8+X+2JgCF7cMBmPsPjhybSYlObByK+uFzMadMp9cI7rD39cPrx8rL/rQmTnGy9Oek03J7a0zl0G4mE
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
B6d7J9gFTl3Z8sJ//vk/fUK+nw==
""")))
seed=64001;R=10000;rng=np.random.default_rng(seed)
print('CPU H64-Audit',sys.version.split()[0],np.__version__,seed,R)
files=[H/(k+'.json') for k in ('plan','holdouts','reject','protocol','prompts')]
for f in files:shutil.copyfile(f,O/f.name)
plan,refs,reject,proto,prompts=[load(O/f.name) for f in files]
assert sha((O/'plan.json').read_bytes())==proto['plan']
assert len(plan)==len(set(x['uid'] for x in plan))==1000
assert set(prompts)=={x['uid'] for x in plan if x['pilot']} and len(prompts)==100
print('SHA256 plan',proto['plan'],'holdouts',len(refs),'rejected',len(reject))
sources={}
for f in sorted(D.glob('*_*.parquet.json')):
 if f.name.startswith(('code_','math_')):
  sources[f.name]=load(f);files.append(f)
files.extend([U/'test.jsonl',U/'by_problem.csv'])
omni=list(map(json.loads,files[-2].read_bytes().splitlines()))
with files[-1].open(encoding='utf-8-sig') as f:meta={int(r['line']):r for r in csv.DictReader(f)}
save('input_hashes.csv',[dict(path=str(p),sha256=sha(p.read_bytes())) for p in files])
held=dict(refs);hashes=set(held.values())
seen=defaultdict(list);grams=defaultdict(list);sizes={};near=[];rows=[]
for ds,n in [('math',200),('omni',300),('code',500)]:
 sub=sorted((x for x in plan if x['ds']==ds),key=lambda x:sha(('H64v1'+x['problem']).encode()))
 assert len(sub)==n
 for rank,x in enumerate(sub):
  uid=x['uid'];s=x['problem'];key=x['source'];lv=x['level']
  assert uid==ds+str(rank).zfill(3) and x['pilot']==(rank<n//10) and x['split']==('val' if rank%10==9 else 'train')
  assert sha(s.encode()) not in hashes and 60<=len(s)<=8000
  if ds=='omni':
   j=int(key);r=omni[j-1];m=meta[j]
   assert r['problem']==s and float(m['difficulty'])==lv>=6 and 'omni/'+key not in held
   dom=r['domain'];dom=[dom] if isinstance(dom,str) else dom
   topics=[t.split('->')[1].strip() if '->' in t else t.strip() for t in dom]
   src=m['source'];level=float(lv);band=m['band']
  else:
   fn,idx=key.rsplit('#',1);r=sources[fn][int(idx)]
   assert fn.startswith(ds+'_')
   if ds=='math':
    assert r['problem']==s and r['level']==lv
    topics=[fn.split('_train-')[0][5:]];level=int(lv[-1]);band=lv;src='MATH'
   else:
    assert r['description']==s and r['cf_rating']==lv>=1500
    src=fn.split('-')[1];level=int(lv);band=str(level//300*300)+'–'+str(level//300*300+299)
    topics=tags[fn][idx]
  norm=''.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
  seen[norm].append(uid)
  g={norm[j:j+10] for j in range(len(norm)-9)}
  votes=Counter(k for t in g for k in grams[t])
  for k,c in sorted(votes.items()):
   ratio=c/min(len(g),sizes[k])
   if ratio>=.60:near.append(dict(left=k,right=uid,overlap=ratio))
  for t in g:grams[t].append(uid)
  sizes[uid]=len(g)
  rows.append(dict(uid=uid,ds=ds,split=x['split'],pilot=int(x['pilot']),level=level,band=band,chars=len(s),words=len(s.split()),source=src,topics='|'.join(sorted(set(topics))) or 'unknown',key=key))
print('Normalized duplicates',1000-len(seen),'near pairs >=0.60',len(near))
save('tasks.csv',rows)
save('near.csv',near or [dict(left='',right='',overlap='')])
(O/'duplicates.json').write_text(json.dumps([v for v in seen.values() if len(v)>1]))
stats=[];cats=[];tests=[];draws={};div=[]
for ds in ['math','omni','code']:
 a=[r for r in rows if r['ds']==ds];n=len(a);p=n//10
 masks=np.zeros((R+1,n),bool);masks[0]=[r['pilot'] for r in a]
 for split in ['train','val']:
  ix=np.array([i for i,r in enumerate(a) if r['split']==split]);k=int(masks[0,ix].sum())
  assert len(ix)==10*k
  z=np.argpartition(rng.random((R,len(ix))),k-1,axis=1)[:,:k]
  masks[1+np.arange(R)[:,None],ix[z]]=True
 assert np.all(masks.sum(1)==p)
 draws[ds+'_pilot_indices']=np.where(masks)[1].reshape(R+1,p).astype('int16')
 groups={'full':np.ones(n,bool),'pilot':masks[0],'rest':~masks[0]}
 for split in ['train','val']:
  cond=np.array([r['split']==split for r in a])
  for label in ['pilot','rest']:groups[label+'_'+split]=groups[label]&cond
 def test(key,v):
  draws[ds+'_'+key]=v
  lo,hi=np.quantile(v[1:],[.025,.975])
  tests.append(dict(ds=ds,metric=key,observed=v[0],null_low=lo,null_high=hi,p=(1+int((v[1:]>=v[0]-1e-12).sum()))/(R+1),holm=0.))
 print('\n',ds,'pilot',p,'rest',n-p)
 for field in ['level','chars','words']:
  v=np.array([r[field] for r in a],float)
  for label,sel in groups.items():
   t=v[sel];q=np.quantile(t,[0,.1,.25,.5,.75,.9,1])
   stats.append(dict(ds=ds,field=field,group=label,n=len(t),mean=t.mean(),sd=t.std(),min=q[0],p10=q[1],p25=q[2],median=q[3],p75=q[4],p90=q[5],max=q[6]))
  print(field,'medians pilot/rest/full',*[round(float(np.median(v[groups[l]])),2) for l in ['pilot','rest','full']])
  order=v.argsort();ends=np.r_[np.diff(v[order])!=0,True]
  c=masks[:,order].cumsum(axis=1,dtype=np.int32)[:,ends]
  test(field+'_KS',np.max(abs(c/p-(np.arange(1,n+1)[ends]-c)/(n-p)),axis=1))
 for field in ['topics','band']+(['source'] if ds!='math' else []):
  strings=[r[field].split('|') for r in a];names=sorted(set().union(*strings))
  binary=np.array([[t in s for t in names] for s in strings],float)
  X=binary/binary.sum(1,keepdims=True)
  cnt=masks.astype(float)@X
  tv=np.abs(cnt/p-(X.sum(0)-cnt)/(n-p)).sum(1)/2
  test(field+'_TV',tv)
  for label,sel in groups.items():
   prob=X[sel].mean(0);pos=prob[prob>0]
   div.append(dict(ds=ds,field=field,group=label,n=int(sel.sum()),represented=len(pos),total=len(names),effective=np.exp(-pos@np.log(pos)),absent_mass=X[:,prob==0].sum()/n))
  for j,name in enumerate(names):
   rec=dict(ds=ds,field=field,name=name)
   for label,sel in groups.items():rec[label]=int(binary[sel,j].sum())
   rec.update(delta_pp=100*(rec['pilot']/p-rec['rest']/(n-p)),expected=rec['full']/10,prob_missing=float((cnt[1:,j]==0).mean()))
   cats.append(rec)
  if field=='topics':
   miss=[name for j,name in enumerate(names) if cnt[0,j]==0]
   print('Topics covered',len(names)-len(miss),'/',len(names),'absent',miss)
   print('Missing topic mass %.2f%%, simulated range %.2f–%.2f%%'%tuple(100*np.r_[X[:,cnt[0]==0].sum()/n,np.quantile((cnt[1:]==0)@X.mean(0),[.025,.975])]))
best=0
for i,r in enumerate(sorted(tests,key=lambda x:x['p'])):
 best=max(best,min(1,r['p']*(len(tests)-i)));r['holm']=best
print('\nPilot vs rest. Null interval from 10000 samples preserving dataset and split.')
for t in tests:print('%(ds)s %(metric)s %(observed).4f null [%(null_low).4f, %(null_high).4f] p=%(p).5f Holm=%(holm).5f'%t)
print('Holm < .05',[(t['ds'],t['metric']) for t in tests if t['holm']<.05])
print('Largest topic gaps by prevalence in percentage points')
for ds in ['math','omni','code']:
 for r in sorted([r for r in cats if r['field']=='topics' and r['ds']==ds],key=lambda t:-abs(t['delta_pp']))[:4]:
  print(ds,r['name'],r['pilot'],'vs',r['rest'],'delta %+.2f'%r['delta_pp'])
for name,data in [('numeric',stats),('categories',cats),('diversity',div),('tests',tests)]:save(name+'.csv',data)
np.savez_compressed(O/'draws.npz',**draws)
(O/'method.txt').write_text("""Seed 64001. Unit = problem. Pilot flags verified by H64v1 sorted rank.
Draws row 0 is observed. Indices within each dataset in tasks.csv order, zero based.
KS = max CDF gap, TV = half L1 on category shares, fractional weights for multiple tags.
categories.csv counts each topic once per task. Code source is a shard, not a subject.
Code tags: deepmind/code_contests 802411c3010cb00d1b05bad57ca77365a3c699d6 cf_tags.
Effective categories = exp(Shannon entropy). Missing mass uses full pool shares.
Upper tail empirical p with +1 correction, Holm across all tests. Null intervals are not effect CIs.
No significant differences does not establish equivalence. Limited to selected 1000 tasks.
Only first six CodeContests train shards. Prompt lengths are problem characters and whitespace words.
Exact raw SHA against stored references only. near.csv within plan uses normalized 10-gram containment >=60%.
No semantic leakage guarantee, no measured reasoning lengths, no activation or model quality estimates.
""",encoding='utf-8')
print('OK 1000 tasks, 100 pilot, 90 train + 10 val')

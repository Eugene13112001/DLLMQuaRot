import sys,json,hashlib,zipfile,gzip,csv,math,itertools,statistics,collections,os
from pathlib import Path
from statistics import median,mean
from collections import Counter,defaultdict
O=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def save(name,x):(O/name).write_bytes(enc(x))
def table(name,v):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in v for k in r)))
  w.writeheader();w.writerows(v)
def period(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,3*k)
  if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
 return 0
def cycle(t,k):
 if not k:return None
 u=t[-k:];return min(tuple(u[j:]+u[:j]) for j in range(k))
def diff(t,u):return next((i for i,(l,r) in enumerate(itertools.zip_longest(t,u)) if l!=r),None)
def parse(blob,t,branch):
 events=[];blocks=defaultdict(lambda:[0,0]);n=0
 for n,line in enumerate(gzip.decompress(blob).splitlines(),1):
  x=json.loads(line);b=x['block'];c=x['chosen'];h=x['hidden']
  blocks[b][0]+=len(c);blocks[b][1]+=1
  for k in c:
   j=b+k
   if j<len(t):assert j>=0 and t[j]==x['tokens'][h.index(k)],(n,j)
  if branch and x['h17']!=c:
   state=dict(x);state['chosen']=state.pop('h17')
   events.append([n,sha(enc(state)),x])
 return n,dict(blocks),events
def speed(blocks,b,end):
 a=[blocks.get(i) for i in range(b,end,32)]
 if a and all(x and x[0]==32 for x in a):return 32*len(a)/sum(x[1] for x in a)
def features(x,t,out,blocks,base):
 b=x['block'];h=x['hidden'];p=x['probs'];k=x['chosen'][0];old=x['h17'][0]
 j=h.index(k);q=h.index(old);s=sorted(p,reverse=True)
 order=sorted(h,key=lambda l:(-p[h.index(l)],l!=x['q'][0],l))
 a=dict(block=b,step=x['step'],position=b+k,old_position=b+old,rank=order.index(k)+1,
  hidden=len(h),distance=abs(k-old),direction=k-old,prob=p[j],old_prob=p[q],top=s[0],gap=s[0]-s[1] if len(h)>1 else None,
  prob_drop=p[q]-p[j],token=x['tokens'][j],old_candidate=x['tokens'][q],
  hist_speed=speed(base,b-128,b),same_as_final_H17=int(t[b+k]==x['tokens'][j]) if 0<=b+k<len(t) else None)
 for w in (32,64,128):
  end=b+32+w;start=b+32
  if start>=0 and end<=min(len(out),len(t)):
   a['changed_next'+str(w)]=sum(l!=r for l,r in zip(t[start:end],out[start:end]))
   a['speed'+str(w)]=speed(blocks,start,end)
   a['base_speed'+str(w)]=speed(base,start,end)
   if a['speed'+str(w)] and a['base_speed'+str(w)]:a['delta_speed'+str(w)]=a['speed'+str(w)]-a['base_speed'+str(w)]
 return a
rows=[];sources={};cache={};inputs={};members=defaultdict(list);errors=[]
E=gzip.open(O/'edits.jsonl.gz','wb')
def analyze(num,z,manifest,plan):
 def read(n):
  v=z.read(n);assert sha(v)==manifest[n],n
  return v
 ds=plan.get('ds','aime');m=plan['mode'];i=plan['id'];arm=plan['arm']
 key=f'{ds}_{i}_{m}';stem=key if num>=31 else f'{i}_{m}'
 f=stem+'_'+arm;name=f'H{num}/'+f
 src='source/'+(key+('_h17' if ds=='omni' else '') if num>=31 else stem)
 if (num,key) not in sources:
  raw=read(src+'.json');base=json.loads(raw);t=base['token_ids'];blob=read(src+'.jsonl.gz')
  assert sha(blob)==base['trace_sha'] and len(t)==24576 and period(t)
  bid=sha(enc(t));sig=(bid,sha(blob))
  if sig not in cache:cache[sig]=parse(blob,t,False)[1]
  sources[num,key]=(t,bid,cache[sig],sha(raw),sha(blob))
 t,bid,base,srcsha,trsha=sources[num,key]
 raw=read(f+'.json');d=json.loads(raw);out=d['token_ids'];blob=read(f+'.jsonl.gz')
 assert d['id']==i and d['mode']==m and d['arm']==arm and sha(blob)==d['trace_sha']
 assert d.get('source_sha',srcsha)==srcsha and d.get('trace_source_sha',trsha)==trsha
 limit=d['limit'];rb=d['rollback'];cut=t[:limit]
 assert len(out)<=limit and d['spent']==len(out)+d['discarded']<=24576 and out[:rb]==t[:rb]
 n,blocks,events=parse(blob,out,True)
 assert n==d['passes'] and len(events)==d['edits']
 first=d.get('expected_first',d.get('first',0))
 assert (events[0][0] if events else 0)==first
 if events:assert events[0][2]['chosen']==d.get('expected_choice',d.get('choice'))
 k=period(out);kc=period(cut);correct=int(d['correct']);assert k==d['terminal']
 if ds=='aime':assert correct==int(d['pred'] in d['gold'])
 kind='multi' if len(events)>1 else 'single' if events else 'noop'
 action=[[j,s,x['chosen']] for j,s,x in events]
 aid=sha(enc([key,bid,action]));uid=sha(enc([aid,limit,d['discarded']]))
 cat='correct' if correct else 'loop' if k else 'no_answer' if d['pred'] is None else 'wrong'
 row=dict(name=name,study=num,key=key,ds=ds,mode=m,id=i,arm=arm,kind=kind,edits=len(events),uid=uid,action=aid,
  output_sha=sha(enc(out)),json_sha=sha(raw),trace_sha=sha(blob),source_tokens=bid,source_trace=trsha,via=d.get('via',d.get('reused')),
  limit=limit,rollback=rb,discarded=d['discarded'],spent=d['spent'],length=len(out),passes=n,
  grade=d.get('grade_status','aime'),pred=d['pred'],gold=d['gold'],correct=correct,result=cat,period=k,
  loop=int(bool(k)),same_cycle=int(bool(k) and cycle(out,k)==cycle(t,period(t))),
  cut_period=kc,cut_without_repeat=int(not kc),escape=int(bool(events and kc and not k and out!=cut)),
  first_diff=diff(cut,out),onset=d['onset'],same_cut=int(out==cut),first=first)
 if events:
  j,state,x=events[0];row.update(state=state,**features(x,t,out,blocks,base))
  row['offset_from_onset']=row['position']-d['onset']
  row['comparison']=sha(enc([key,bid,j,state,limit,rb,d['discarded']]))
 for j,state,x in events:E.write(enc(dict(name=name,uid=uid,n=j,state=state,event=x))+b'\n')
 rows.append(row);members[uid].append(row)
for num,expected in [(29,60),(30,180),(31,28),(32,95)]:
 path=Path(f'dream_h{num}_rewind_24576_v1/h{num}.zip')
 digest=sha(path.read_bytes());sf=path.with_suffix('.zip.sha256')
 if sf.exists():assert digest==sf.read_text().split()[0],path
 inputs[str(num)]=dict(path=str(path.resolve()),sha256=digest)
 with zipfile.ZipFile(path) as z:
  m=json.loads(z.read('manifest.json'));p=z.read('plan.json');assert sha(p)==m['plan.json']
  jobs=json.loads(p);assert len(jobs)==expected
  (O/f'plan{num}.json').write_bytes(p)
  print('H',num,'planned',len(jobs),digest)
  for j,r in enumerate(jobs,1):
   try:analyze(num,z,m,r)
   except Exception as e:
    import traceback
    errors.append(dict(study=num,job=r,error=traceback.format_exc()));print('ERROR',num,j,repr(e))
   if j%30==0 or j==expected:print('Checked',j,'/',expected,flush=True)
E.close();save('inputs.json',inputs);save('errors.json',errors)
table('all.csv',rows)
unique=[];conflicts=[];mapping=[]
for uid,v in members.items():
 clash=len({(x['output_sha'],x['correct'],str(x['pred'])) for x in v})>1
 if clash:conflicts.extend(v)
 for x in v:mapping.append(dict(name=x['name'],uid=uid,action=x['action'],representative=v[0]['name'],copies=len(v),conflict=int(clash)))
 if not clash and v[0]['edits']:
  unique.append(dict(v[0],aliases=' '.join(x['name'] for x in v),copies=len(v)))
table('mapping.csv',mapping);table('conflicts.csv',conflicts)
table('unique.csv',unique);table('no_edit.csv',[x for x in rows if not x['edits']])
print('Verified',len(rows),'errors',len(errors),'no edit',sum(not r['edits'] for r in rows),'conflicting groups',len({x['uid'] for x in conflicts}))
print('Unique actions',len({x['action'] for x in unique}),'action-budget records',len(unique),'by kind',dict(Counter(x['kind'] for x in unique)))
if errors or conflicts:print('WARNING incomplete: inspect errors.json and conflicts.csv before interpreting.')
def group(v,k):
 a=defaultdict(list)
 for r in v:a[r[k]].append(r)
 return a
def stat(v):
 return dict(n=len(v),cases=len(set(x['key'] for x in v)),correct=sum(x['correct'] for x in v),loops=sum(x['loop'] for x in v),
  same_cycle=sum(x['same_cycle'] for x in v),escape=sum(x['escape'] for x in v),cut_clear=sum(x['cut_without_repeat'] for x in v),
  wrong=sum(x['result']=='wrong' for x in v),no_answer=sum(x['result']=='no_answer' for x in v))
summ=[];med=[];case=[];pairs=[];contrast=[]
pre='rank distance direction prob prob_drop top gap hidden step hist_speed'.split()
post='same_as_final_H17 changed_next32 changed_next64 changed_next128 speed32 speed64 speed128 delta_speed32 delta_speed64 delta_speed128'.split()
for key,v in group(unique,'key').items():
 case.append(dict(key=key,**stat(v),success=' '.join(x['name'] for x in v if x['correct'])))
table('cases.csv',case)
single=[x for x in unique if x['kind']=='single']
for state,v in group(single,'comparison').items():
 for a,b in itertools.combinations(v,2):
  if a['position']==b['position']:continue
  p=dict(key=a['key'],mode=a['mode'],ds=a['ds'],comparison=state,left=a['name'],right=b['name'],L=a['result'],R=b['result'],
   answer_changed=int(a['pred']!=b['pred']),output_changed=int(a['output_sha']!=b['output_sha']),correct_delta=b['correct']-a['correct'],escape_delta=b['escape']-a['escape'])
  for f in pre+post+['position','old_position','token','pred','period']:
   p['L_'+f]=a.get(f);p['R_'+f]=b.get(f)
  pairs.append(p)
table('position_pairs.csv',pairs)
for m in ['all','qumix_k4v4','dllm_kvq_k4v4']:
 v=[x for x in unique if m=='all' or x['mode']==m]
 print('\n',m)
 for ds in ['all','aime','omni']:
  for kind in ['all','single','multi']:
   w=[x for x in v if (ds=='all' or x['ds']==ds) and (kind=='all' or x['kind']==kind)]
   if w:
    summ.append(dict(mode=m,ds=ds,kind=kind,**stat(w)))
    if ds=='all' or kind=='all':print(ds,kind,stat(w))
 w=[x for x in v if x['kind']=='single']
 for label,g in group(w,'result').items():
  values={}
  for f in pre+post:
   vals=[x[f] for x in g if x.get(f)!=None]
   if vals:
    values[f]=round(median(vals),4)
    med.append(dict(mode=m,result=label,feature=f,phase='pre' if f in pre else 'post',n=len(vals),median=median(vals),avg=mean(vals)))
  print('single',label,len(g),{f:values.get(f) for f in ['rank','distance','prob','hidden','changed_next32','delta_speed128']})
 pp=[p for p in pairs if m=='all' or p['mode']==m]
 print('Position pairs',len(pp),'cases',len(set(p['key'] for p in pp)),'different correctness',sum(bool(p['correct_delta']) for p in pp))
 for target in ['correct','escape']:
  for f in pre+post:
   dif=defaultdict(list)
   for state,g in group(w,'comparison').items():
    if target=='escape' and any(x['cut_without_repeat'] for x in g):continue
    a,b=([x[f] for x in g if x[target]==j and x.get(f)!=None] for j in [1,0])
    if a and b:dif[(g[0]['ds'],g[0]['id'])].append(mean(a)-mean(b))
   z=[mean(l) for l in dif.values()]
   if not z:continue
   pos=sum(t>1e-10 for t in z);neg=sum(t< -1e-10 for t in z);n=pos+neg
   p=min(1.,2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/2**n)
   contrast.append(dict(mode=m,target=target,feature=f,phase='pre' if f in pre else 'post',ids=len(z),positive=pos,negative=neg,delta=mean(z),sign_p=p))
for j,x in enumerate(sorted(contrast,key=lambda r:r['sign_p'])):
 adj=max(adj if j else 0,min(1.,x['sign_p']*(len(contrast)-j)));x['holm']=adj
 if x['phase']=='pre' and x['feature'] in ['rank','distance','prob'] and x['mode']=='all':print('Within state',x)
table('summary.csv',summ);table('medians.csv',med);table('within_state.csv',contrast)
print('Correct cases',sorted({x['key'] for x in unique if x['correct']}))
print('Exploratory selected H17 loops. Correctness from saved grades. Metadata and post-edit features are not online predictors.')
print('Speeds = tokens per pass over complete blocks. Next windows start after intervention block. Missing windows omitted.')
print('Escape requires terminal repetition in equal-budget H17 and none in edited output. Same cycle compares exact periodic tails modulo phase.')
print('Sign tests: success minus failure averaged within state, then dataset/ID. Holm over all reported tests. Pairs are dependent.')
print('No general benchmark accuracy or timing claims.')

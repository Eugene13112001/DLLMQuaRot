import sys,json,csv,gzip,hashlib,itertools,collections
from pathlib import Path
D,O=map(Path,sys.argv[1:])
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(f,x):f.write_text(json.dumps(x,ensure_ascii=False,indent=1))
def terminal(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,3*k)
  if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
 return 0
def table(name,v):
 if not v:return
 with (O/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in v for k in x)))
  w.writeheader();w.writerows(v)
arms=['Random','RandomBefore','EarlyRewind']
raw=(D/'plan.json').read_bytes();(O/'plan.json').write_bytes(raw)
plan=[r for r in json.loads(raw) if r['arm'] in arms]
snap={p.name for p in D.glob('*.json')}
keys=sorted(set(r['key'] for r in plan))
assert len(plan)==3*len(keys)==len(set((r['key'],r['arm']) for r in plan))
data={};summary=[];bad={};missing=[];details={};events={}
print('Cases',len(keys),'arms',len(plan),'snapshot FINISHED', 'FINISHED' in snap or (D/'FINISHED').exists())
for r in plan:
 key,a=r['key'],r['arm'];stem=key+'_'+a
 f=D/(stem+'.json');g=D/(stem+'.jsonl.gz')
 if f.name not in snap:missing.append(stem);continue
 try:
  buf=f.read_bytes();x=json.loads(buf);t=x['token_ids']
  assert all(x[k]==v for k,v in r.items()),'plan'
  assert x['spent']==len(t)+x['discarded']<=24576 and terminal(t)==x['terminal'],'budget/loop'
  assert sha(g.read_bytes())==x['trace_sha'],'trace checksum'
  edits=[];event=None;n=0
  with gzip.open(g,'rt',encoding='utf8') as stream:
   for n,line in enumerate(stream,1):
    z=json.loads(line)
    if z['chosen']!=z['h17']:edits.append(n)
    if n==x['target']:
     state=dict(z);state['chosen']=state.pop('h17')
     assert sha(json.dumps(state,ensure_ascii=False,sort_keys=True).encode())==x['state_sha'],'state'
     assert len(z['chosen'])==1 and len(z['h17'])==1
     p=z['chosen'][0];j=z['hidden'].index(p)
     assert z['block']+p==x['position'] and z['block']+z['h17'][0]==x['old_position'],'position'
     assert z['tokens'][j]==x['candidate'] and z['probs'][j]==x['prob'],'candidate'
     event=z
  assert n==x['passes'] and (not x['target'] or event is not None),'target'
  assert edits==([x['first']] if x['first'] else []) and len(edits)==x['edits'],'edit'
  if edits:assert event['chosen']==x['choice']
  label='OK' if x['correct'] else 'LOOP' if x['terminal'] else 'NO_ANSWER' if x['pred'] is None else 'WRONG'
  x['label']=label
  row={k:v for k,v in x.items() if k not in ('token_ids','text','raw_text','prompt')}
  row.update(json_sha=sha(buf),relative_to_onset=x['position']-x['onset'] if event else None)
  summary.append(row);events[stem]=event;data[key,a]=x
 except Exception as e:bad[stem]=repr(e);print('ERROR',stem,repr(e))
print('Verified',len(summary),'pending',len(missing),'errors',len(bad))
print('Pending',missing)
pairs=[]
def diff(t,u):
 return next((i for i,(l,r) in enumerate(itertools.zip_longest(t,u)) if l!=r),None)
def snippet(s,i):return s[max(0,i-100):i+220] if i is not None else ''
def tag(x):
 return '%s@%s %s(%s)'%(x.get('position','-'),x['target'],x['label'],x['pred'])
for a,b in itertools.combinations(arms,2):
 print('\n',a,'vs',b,'| position@pass')
 v=[]
 for key in keys:
  if (key,a) not in data or (key,b) not in data:continue
  x,y=data[key,a],data[key,b];assert x['source_sha']==y['source_sha'] and x['protocol']==y['protocol']
  state=bool(x['target'] and x['target']==y['target'] and x['state_sha']==y.get('state_sha'))
  budget=x['limit']==y['limit'] and x['rollback']==y['rollback']
  both=bool(x['edits'] and y['edits'])
  pos=x.get('position')!=y.get('position') if x['target'] and y['target'] else None
  kind=('no_edit' if not both else 'different_state' if not state else 'different_budget' if not budget else 'position_only' if pos else 'same_choice')
  i=diff(x['token_ids'],y['token_ids']);j=diff(x['text'],y['text'])
  r=dict(key=key,dataset=x['ds'],mode=x['mode'],left=a,right=b,kind=kind,same_state=state,same_budget=budget,
   different_position=pos,first_token_diff=i,first_text_diff=j,same_output=i is None,same_answer=x['pred']==y['pred'],
   same_label=x['label']==y['label'],correct_delta=int(y['correct'])-int(x['correct']),
   loop_delta=int(bool(y['terminal']))-int(bool(x['terminal'])),same_trace=x['trace_sha']==y['trace_sha'])
  for side,z in [('L',x),('R',y)]:
   for k in 'position target step block old_position rank prob candidate reason edits onset rollback limit length pred label correct terminal escape_vs_cut via state_sha'.split():r[side+'_'+k]=z.get(k)
  pairs.append(r);v.append(r)
  if kind!='same_choice' or i is not None or not r['same_label']:
   print(key,kind,tag(x),'->',tag(y),'first token diff',i,'limit',x['limit'],y['limit'])
   details[key+'_'+a+'_vs_'+b]=dict(pair=r,left=snippet(x['text'],j),right=snippet(y['text'],j),
    tokens_left=x['token_ids'][max(0,i-12):i+25] if i is not None else [],tokens_right=y['token_ids'][max(0,i-12):i+25] if i is not None else [])
 print('Ready pairs',len(v),'different absolute positions',sum(z['different_position'] is True for z in v))
 for k in sorted(set(z['kind'] for z in v)):
  w=[z for z in v if z['kind']==k]
  print(k,len(w),'output changed',sum(not z['same_output'] for z in w),'answer changed',sum(not z['same_answer'] for z in w),
   'correct L/R',sum(z['L_correct'] for z in w),sum(z['R_correct'] for z in w),
   'right wins/losses',sum(z['correct_delta']==1 for z in w),sum(z['correct_delta']==-1 for z in w),
   'loops L/R',sum(bool(z['L_terminal']) for z in w),sum(bool(z['R_terminal']) for z in w))
print('Complete triples',sum(all((k,a) in data for a in arms) for k in keys),'/',len(keys))
print('Token offsets are zero-based. Only position_only isolates a position switch at equal state and budget.')
table('branches.csv',summary);table('pairs.csv',pairs)
dump(O/'events.json',events);dump(O/'differences.json',details);dump(O/'status.json',dict(missing=missing,errors=bad,plan_sha=sha(raw)))

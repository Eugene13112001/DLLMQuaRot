import sys,hashlib,json,csv,io,zipfile,gzip,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
O=Path(__file__).parent
src=Path(sys.argv[1])
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def save(n,x):(O/n).write_bytes(enc(x))
def table(n,v):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in v for k in r)) or ['empty'])
  w.writeheader();w.writerows(v)
def group(v,*keys):
 d=defaultdict(list)
 for r in v:d[tuple(r[k] for k in keys)].append(r)
 return d
def by(v,k):return [r for r in v if r['mode']==k or k=='all']
def read(n):return list(csv.DictReader(io.StringIO(z.read(n+'.csv').decode('utf-8-sig'))))
digest=sha(src.read_bytes())
assert digest=='8e1c9b33a1e1ef1af5a85e3354b3d2b344e2b0703a931b6894ee2d5f46dba7c6','Wrong H33 archive'
with zipfile.ZipFile(src) as z:
 manifest=json.loads(z.read('manifest.json'))
 for f,h in manifest.items():assert sha(z.read(f))==h,f
 assert not json.loads(z.read('errors.json')) and not read('conflicts')
 U=read('unique');A=read('all');mapping=read('mapping')
 events=[json.loads(l) for l in gzip.decompress(z.read('edits.jsonl.gz')).splitlines()]
save('input.json',dict(path=str(src),sha256=digest,manifest=manifest))
uid={x['uid']:x for x in U}
ev=group(events,'name')
assert len(uid)==len(U) and len(A)==len(mapping) and {x['uid'] for x in A if int(x['edits'])}==set(uid)
assert len({r['action'] for r in U})==len(U)
first={};selected=[]
for x in U:
 for k in 'rank distance position old_position hidden first edits correct escape loop cut_without_repeat limit rollback period same_cycle'.split():x[k]=int(x[k])
 a=ev[x['name'],];assert len(a)==x['edits']
 assert a[0]['n']==x['first'] and x['state']==a[0]['state']
 for item in a:
  e=item['event'];state=dict(e);state['chosen']=state.pop('h17')
  assert sha(enc(state))==item['state'] and item['uid']==x['uid']
  selected.append(item)
 e=a[0]['event'];first[x['uid']]=e
 assert len(e['chosen'])==len(e['h17'])==1 and x['position']==e['block']+e['chosen'][0]
 assert x['old_position']==e['block']+e['h17'][0] and x['distance']==abs(x['position']-x['old_position'])
 r=x['rank'];d=x['distance'];h=x['hidden'];assert 1<=r<=h and d>0
 x.update(relative=r/h,rank_bin='01' if r==1 else '02-05' if r<=5 else '06-10' if r<=10 else '11-15' if r<=15 else '16-20' if r<=20 else '21+',
  dist_bin='01-04' if d<=4 else '05-08' if d<=8 else '09-12' if d<=12 else '13-16' if d<=16 else '17+',
  rel_bin=['00-20','20-40','40-60','60-80','80-100'][(5*r-1)//h],
  eligible=1-x['cut_without_repeat'],wrong=int(x['result']=='wrong'),no_answer=int(x['result']=='no_answer'),
  correct_escape=int(x['correct'] and x['escape']),mid=int(6<=r<=15),far=int(d>=9))
with gzip.open(O/'unique_edits.jsonl.gz','wb') as f:
 for x in selected:f.write(enc(x)+b'\n')
S=[x for x in U if x['kind']=='single'];M=[x for x in U if x['kind']=='multi']
assert (len(A),len(U),len(S),len(M),len(group(U,'key')))==(363,168,155,13,19)
print('Verified all / unique / single / multi',len(A),len(U),len(S),len(M))
table('unique',U);table('multi',M);table('mapping',mapping)
modes=['all','qumix_k4v4','dllm_kvq_k4v4']
def ratio(a,b):return round(a/b,5) if b else None
def stats(v):
 t={k:sum(r[k] for r in v) for k in 'correct wrong no_answer loop same_cycle eligible escape correct_escape'.split()}
 return dict(n=len(v),cases=len(group(v,'key')),ids=len(group(v,'ds','id')),**t,
  acc=ratio(t['correct'],len(v)),escape_rate=ratio(t['escape'],t['eligible']),
  acc_given_escape=ratio(t['correct_escape'],t['escape']),
  case_avg_acc=round(mean(mean(r['correct'] for r in w) for w in group(v,'key').values()),5))
bins=[];cases=[]
for m in modes:
 print('\n',m,'| bin n cases correct/n escape/eligible correct_among_escape')
 for ds in ['all','aime','omni']:
  v=[r for r in by(U,m) if ds=='all' or ds==r['ds']]
  for kind in ['all','single','multi']:
   w=[r for r in v if kind=='all' or kind==r['kind']]
   if not w:continue
   bins.append(dict(mode=m,ds=ds,kind=kind,axis='overall',**stats(w)))
   if ds=='all':print(kind,len(w),'correct',stats(w)['correct'],'escape',stats(w)['escape'])
   if kind!='single':continue
   for axis in [('rank_bin',),('dist_bin',),('rel_bin',),('rank_bin','dist_bin'),('rel_bin','dist_bin')]:
    for k,g in sorted(group(w,*axis).items()):
     t=stats(g);bins.append(dict(mode=m,ds=ds,kind=kind,axis='+'.join(axis),**dict(zip(axis,k)),**t))
     if ds=='all' and len(axis)==1:
      print(axis[0],k[0],len(g),t['cases'],str(t['correct'])+'/'+str(len(g)),str(t['escape'])+'/'+str(t['eligible']),str(t['correct_escape'])+'/'+str(t['escape']))
table('bins',bins)
for (key,),v in group(U,'key').items():
 for kind,g in [('all',v),('single',[x for x in v if x['kind']=='single']),('multi',[x for x in v if x['kind']=='multi'])]:
  if g:cases.append(dict(key=key,kind=kind,**stats(g),wins=' | '.join(x['name'] for x in g if x['correct'])))
table('cases',cases)
focus=[r for r in U if r['ds']=='aime' and r['id'] in ['82','89','2023']]
table('focus',focus)
print('\nSuccessful interventions on AIME 82 89 2023')
for x in focus:
 if x['correct']:print(x['key'],x['aliases'],'edits',x['edits'],'pass',x['first'],'old/new',x['old_position'],x['position'],'rank',x['rank'],'distance',x['distance'],'answer',x['pred'])
# Matched comparisons. One difference per stratum, then per case and per problem.
tests=[];details=[]
for m in modes:
 for name,which,strata in [
  ('mid_vs_top5',lambda x:1 if x['mid'] else 0 if x['rank']<=5 else None,['comparison']),
  ('mid_vs_16plus',lambda x:1 if x['mid'] else 0 if x['rank']>=16 else None,['comparison']),
  ('far_vs_near',lambda x:x['far'],['comparison']),
  ('far_same_rank_bin',lambda x:x['far'],['comparison','rank_bin']),
  ('mid_same_dist_bin',lambda x:x['mid'],['comparison','dist_bin']),
  ('multi_vs_single',lambda x:int(x['kind']=='multi'),['key','limit','rollback'])]:
  for target in ['correct','escape']:
   v=by(U if name=='multi_vs_single' else S,m)
   per=defaultdict(list)
   for st,g in group(v,*strata).items():
    a,b=([x[target] for x in g if which(x)==j and (target!='escape' or x['eligible'])] for j in [1,0])
    if not a or not b:continue
    delta=mean(a)-mean(b);x=g[0]
    per[x['ds'],x['id'],x['mode']].append(delta)
    details.append(dict(mode=m,test=name,target=target,key=x['key'],stratum=str(st),n1=len(a),n0=len(b),delta=delta))
   pid=defaultdict(list)
   for (ds,i,mode),v in per.items():pid[ds,i].append(mean(v))
   z=[mean(v) for v in pid.values()]
   pos=sum(d>1e-10 for d in z);neg=sum(d< -1e-10 for d in z);n=pos+neg
   p=min(1.,2*sum(math.comb(n,i) for i in range(min(pos,neg)+1))/2**n) if n else 1.
   tests.append(dict(mode=m,test=name,target=target,ids=len(z),wins=pos,losses=neg,ties=len(z)-n,delta_pp=round(100*mean(z),3) if z else None,p=p))
adj=0
for j,x in enumerate(sorted(tests,key=lambda x:x['p'])):
 adj=max(adj,min(1.,(len(tests)-j)*x['p']));x['holm']=adj
table('tests',tests);table('strata',details)
print('\nExploratory paired tests by problem: IDs W/L/T delta_pp p Holm')
for x in tests:
 if x['mode']=='all':print(x['test'],x['target'],x['ids'],x['wins'],x['losses'],x['ties'],x['delta_pp'],round(x['p'],5),round(x['holm'],5))
# Exact matching only, including unobserved candidate positions.
ref={x['key']:x['uid'] for x in A if x['study']=='32' and x['arm']=='Random' and x['kind']=='single'}
pol=[];cand=[]
for (state,),v in group(S,'comparison').items():
 x=v[0];e=first[x['uid']];h=e['hidden'];s=e['probs'];b=e['block'];old=e['h17'][0]
 order=sorted(h,key=lambda k:(-s[h.index(k)],k!=e['q'][0],k))
 observed={r['position']:r for r in v}
 assert len(observed)==len(v) and all(order[r['rank']-1]+b==r['position'] for r in v)
 options=[k for k in order if k!=old];N=len(h)
 def rank(k):return order.index(k)+1
 def rel(k):return (abs(5*rank(k)-2*N),rank(k),k)
 far=[k for k in options if abs(k-old)>=9]
 picks={'A':min(options,key=lambda k:(abs(rank(k)-10),rank(k),k)),'B':min(options,key=rel),'C':min(far or options,key=rel)}
 random=next((r for r in v if ref.get(r['key'])==r['uid']),None)
 for k in options:
  r=observed.get(k+b)
  cand.append(dict(key=x['key'],state=state,position=k+b,rank=rank(k),distance=abs(k-old),prob=s[h.index(k)],token=e['tokens'][h.index(k)],observed=bool(r),uid=r['uid'] if r else '',rules=''.join(a for a in picks if picks[a]==k)))
 for a,k in picks.items():
  r=observed.get(k+b)
  pol.append(dict(rule=a,key=x['key'],ds=x['ds'],mode=x['mode'],comparison=state,pass_no=x['first'],limit=x['limit'],rollback=x['rollback'],old=b+old,position=b+k,
   rank=rank(k),hidden=N,distance=abs(k-old),fallback=int(a=='C' and not far),matched=int(bool(r)),uid=r['uid'] if r else '',
   result=r['result'] if r else 'UNKNOWN',correct=r['correct'] if r else None,escape=r['escape'] if r else None,
   reference=int(bool(random)),random_pos=random['position'] if random else None,random_correct=random['correct'] if random else None))
table('candidates',cand);table('policy',pol);table('missing',[x for x in pol if not x['matched']])
coverage=[]
print('\nPolicy coverage on H32 Random states only. Missing = unknown, NOT wrong.')
for m in modes:
 for scope in ['H32','all_states']:
  for a in 'ABC':
   v=[x for x in by(pol,m) if x['rule']==a and (scope=='all_states' or x['reference'])]
   w=[x for x in v if x['matched']]
   t=dict(mode=m,scope=scope,rule=a,states=len(v),matched=len(w),unknown=len(v)-len(w),correct_observed=sum(x['correct'] for x in w),fallback=sum(x['fallback'] for x in v))
   if scope=='H32':
    t.update(same_random=sum(x['position']==x['random_pos'] for x in v),wins=sum(x['correct']>x['random_correct'] for x in w),losses=sum(x['correct']<x['random_correct'] for x in w))
    print(t)
   coverage.append(t)
table('coverage',coverage)
print('H32 reference states',len(ref),'unique missing position-state pairs there',len({(x['comparison'],x['position']) for x in pol if x['reference'] and not x['matched']}))
print('A nearest rank 10. B nearest rank/hidden=0.40. C like B with distance >=9 else B. Ties: lower rank. Exclude original H17 choice.')
print('H33 selected loops only. Exploratory, reused grades. Bins are intervention-weighted. Escape requires a loop in the budget-matched control.')
print('Only single edits enter rule matching. Multi comparison matches case and budget, not state. Tests average by stratum, case, then ID. Holm across all tests.')
print('No nearest observed substitution. Policy results conditional on coverage, no full accuracy estimate.')

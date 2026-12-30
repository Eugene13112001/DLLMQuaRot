from common import *
from tokenizers import Tokenizer
from bisect import bisect_left
from functools import lru_cache
tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
@lru_cache(None)
def lexical(i):return any(c.isalnum() for c in tk.decode([int(i)]))
def cycle(x):
 for k in range(1,min(256,len(x)//3)+1):
  n=max(64,3*k)
  if len(x)>=n and x[-n:-k]==x[-n+k:]:
   j=len(x)-n
   while j and x[j-1]==x[j-1+k]:j-=1
   return k,j
 return 0,len(x)
def locate(x,places,bl,p,token):
 # Longest exact phrase through the anchor. Neither side can cross the start of this block.
 arr=places.get(token,[])
 k=bisect_left(arr,bl)
 if not k:return 0,-1,0
 best=0;where=-1;off=0
 for m in range(k-1,-1,-1):
  a=arr[m];left=0;right=1
  while left<min(p-bl,a,15) and x[p-left-1]==x[a-left-1]:left+=1
  while right<min(bl+32-p,bl-a,len(x)-p,16) and x[p+right]==x[a+right]:right+=1
  if left+right>best:
   best=left+right;where=a;off=left
   if best>=16:break
 return min(16,best),where,off
def features(x,places,bl,j,old):
 p=bl+j
 if bl<=0 or p>=len(x) or p<0:return {}
 new=x[p];length,at,off=locate(x,places,bl,p,new)
 l0,a0,_=locate(x,places,bl,p,old) if new!=old else (length,at,off)
 return dict(old=old,new=new,pos=p,change=int(old!=new),word=int(lexical(new)),span=length,ref=at,offset=off,old_span=l0,old_ref=a0)
def load():
 iv=get(src(155,'inventory.csv'))
 t=get(src(123,'input/traces.csv')).set_index('key')
 meta=get(src(111,'coverage.csv')).set_index('key')
 nt=get(src(150,'traces.csv')).set_index('tag')
 assert set(t.sha)<=set(iv.sha) and set(meta.trace_sha)<=set(iv.sha)
 scores=defaultdict(set);bad=set()
 def grade(h,g):
  if pd.notna(g):scores[h].add(int(g))
 for r in meta.itertuples():grade(r.trace_sha,r.grade)
 for r in nt.itertuples():
  if r.grade_conflict==True:bad.add(r.sha256)
  else:grade(r.sha256,r.native)
 raw=get(src(152,'all.csv.gz')).merge(get(src(137,'timing.csv'))[['id','left','right','fid']],on='id',validate='1:1')
 for r in raw.itertuples():
  for side,k in [('A',r.left),('B',r.right)]:
   if not r.review:grade(t.at[k,'sha'],getattr(r,'gold'+side))
 ctr=get(src(153,'controls.csv')).merge(raw[['id','fid']],on='id')
 for r in ctr.itertuples():
  for k,y in [(r.arm,r.natural_ok),(r.forced,r.forced_ok)]:grade(t.at[r.fid+'_'+k,'sha'],y)
 task=defaultdict(list)
 for r in raw.itertuples():
  for arm,k,j,old,val,other in [('A',r.left,r.B,r.b_initial,r.b_written,r.A),('B',r.right,r.A,r.a_initial,r.a_written,r.B)]:
   task[t.at[k,'sha']].append((r.id,arm,r.bl,j,old,val,other))
 for r in ctr.itertuples():
  task[t.at[r.fid+'_'+r.forced,'sha']].append((r.id,r.forced,r.bl,r.pos,r.old,r.old,r.other))
 sources=iv[iv.primary].set_index(['archive','key'])
 profiles=[];cases=[];obs=[];missing=[];allseq={}
 for part in ['native','edits']:
  for k,u,q,source,blocks,checks in lines(src(155,part+'.jsonl.gz')):
   if (part,k) not in sources.index:continue
   h=sources.at[(part,k),'sha']
   if part=='native':r=nt.loc[k];assert r.sha256==h
   else:r=meta.loc[k];assert r.trace_sha==h
   cap=min(int(r.length),24576)
   x=[]
   for b,ids,ts in blocks:
    for j,value in enumerate(ids):
     if b+j<0 or b+j>=cap:continue
     assert b+j==len(x) and value>=0,(k,b,j,len(x),value)
     x.append(value)
   assert len(x)==cap and h not in allseq,(k,len(x),cap)
   allseq[h]=x
   places=defaultdict(list)
   for i,x0 in enumerate(x):places[x0].append(i)
   per,start=cycle(x)
   digest=sha(js.dumps(x))
   profiles.append(dict(sha=h,key=k,uid=u,mode=q,source=source,archive=part,complete=int(r.complete),length=len(x),digest=digest,period=per,onset=start,cap=int(len(x)==24576),checks=len(checks),grade=next(iter(scores[h])) if len(scores[h])==1 and h not in bad else None,ambiguous=int(len(scores[h])>1 or h in bad)))
   for i,arm,bl,j,old,val,other in task[h]:
    p=bl+j
    f=features(x,places,bl,j,old)
    ok=0<=p<len(x) and x[p]==val
    cases.append(dict(id=i,arm=arm,sha=h,bl=bl,valid=ok,history=bool(f),**f))
   for n,b,step,state,kind,a,f,ta,tf,pa,pf,chosen,masks in checks:
    j,old=(f,tf) if chosen==a else (a,ta)
    v=features(x,places,b,j,old)
    if not v:
     missing.append(dict(sha=h,n=n,kind=kind,reason='no_history' if b<=0 else 'end'));continue
    obs.append(dict(sha=h,n=n,bl=b,step=step,state=state,kind=kind,open=chosen,p=pf if chosen==a else pa,**v))
   if len(profiles)%300==0:print(len(profiles),len(obs),flush=True)
 a=pd.DataFrame(profiles);s=pd.DataFrame(cases)
 assert a.sha.nunique()==len(a)==2687 and len(s)==7340+74
 print('invalid arms',s[~s.valid].shape,'no history',sum(~s.history),'checks',len(obs),len(missing),flush=True)
 save(a,'catalog.csv');save(s,'arms.csv.gz');save(raw,'pairs_input.csv.gz');save(ctr,'controls_input.csv');save(obs,'events.csv.gz');save(missing,'excluded.csv.gz')
 with gzip.open('sequences.jsonl.gz','wb',compresslevel=2) as f:
  for h,x in allseq.items():f.write(js.dumps([h,x])+b'\n')
 Path('sources.json').write_text(json.dumps(refs,indent=2))
if __name__=='__main__':load()

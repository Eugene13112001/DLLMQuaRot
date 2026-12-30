from collect import *
def read(k):return get(k+'.csv.gz')
cat=get('catalog.csv').set_index('sha')
vec=dict(lines('sequences.jsonl.gz'))
p=read('pairs_input');a=read('arms').set_index(['id','arm'])
c=get('controls_input.csv')
def outcome(x,y):
 return 'unknown' if pd.isna(x) or pd.isna(y) else 'gain' if y>x else 'loss' if y<x else 'both_ok' if x else 'both_bad'
@lru_cache(None)
def phrase(h,b):
 # Count exact 8-grams across the next 128 tokens that also occur strictly before this block.
 x=vec[h];w=128
 if b<=0 or len(x)<b+w:return None,None,None
 old=np.array(x[:b],'<i').tobytes();new=np.array(x[b:b+w],'<i').tobytes()
 count=run=best=0
 for j in range(0,(w-7)*4,4):
  seg=new[j:j+32];ix=old.find(seg)
  while ix>=0 and ix%4:ix=old.find(seg,ix+1)
  if ix>=0:run+=1;count+=1;best=max(best,run)
  else:run=0
 return count,best,cycle(x[b:b+w])[0]
def branch(i,k):
 s=a.loc[(i,k)]
 h=s.sha;r=cat.loc[h]
 x=vec[h];b=int(s.bl)
 per=int(r.period>0)
 f={j:s[j] for j in 'sha pos old new change word span ref offset old_span'.split()}
 f.update(size=len(x),cap=r.cap,complete=r.complete,loop=per,start=r.onset,prior_loop=int(per and r.onset<b),period=r.period)
 cnt,run,early=phrase(h,b);f.update(copy=cnt,run=run,self_repeat=early)
 return f
def pair(r,ctrl=False):
 i=r.id;ak,bk=(r.forced,r.arm) if ctrl else ('A','B')
 x=branch(i,ak);y=branch(i,bk);b=r.bl
 prev=b>0 and vec[x['sha']][:b]==vec[y['sha']][:b]
 sa,sb=(r.forced_ok,r.natural_ok) if ctrl else (r.goldA,r.goldB)
 ok=not (not ctrl and r.review)
 if not ok:sa=sb=np.nan
 if ctrl:
  assert prev and x['new']==r.old and y['new']==r.new and sb-sa==r.effect
 else:
  assert vec[x['sha']][b+r.A]==r.a_initial and vec[y['sha']][b+r.B]==r.b_initial
 if b>0:assert pd.notna(x['span']) and pd.notna(y['span'])
 out=dict(id=i,uid=r.uid,mode=r.mode,kind=r.kind,bl=b,step=r.step,conflict=r.conflict,pick=r.pick,strict=r.strict,no_follow=r.no_follow,
  same_prefix=int(prev),review=int(not ok),key=r.case if ctrl else str(i),armA=ak,armB=bk,gradeA=sa,gradeB=sb,outcome=outcome(sa,sb),
  delta=sb-sa,loop_delta=y['loop']-x['loop'],cap_delta=y['cap']-x['cap'],both_end=int(x['complete'] and y['complete']),
  both_cap_or_complete=int((x['complete'] or x['cap']) and (y['complete'] or y['cap'])),
  preloop=int(x['prior_loop'] or y['prior_loop']),clear128=int(b>0 and min(x['start'],y['start'])>=b+128))
 for k,t in [('A',x),('B',y)]:
  for key,val in t.items():out[k+'_'+key]=val
 return out
def pairdata():
 raw=pd.DataFrame([pair(r) for r in p.itertuples()])
 ctr=pd.DataFrame([pair(r,True) for r in c.itertuples()])
 save(raw,'branches.csv.gz');save(ctr,'controlled.csv')
 print('pairs',raw.shape,raw[raw.pick&raw.conflict].groupby(['same_prefix','preloop']).delta.agg(['size','count']),flush=True)
def hidden():
 tr=get(src(159,'retrieval.csv.gz'));iv=get(src(159,'inventory.csv'))
 assert len(tr)==81803
 tr['sha']=tr.key.map(iv.set_index('key').sha)
 ev=read('events');dct={}
 for h,u in tr.groupby('sha'):
  x=vec[h];spots=defaultdict(list)
  for j,val in enumerate(x):spots[val].append(j)
  for r in u.itertuples():
   pos=r.bl+r.side
   if pos>=len(x):
    dct[r.Index]={'excluded':'after_length'};continue
   assert 0<=pos<len(x) and x[pos]==r.final,(r.key,r.n,pos,len(x))
   if pd.notna(r.refpos35):assert r.refpos35<r.bl and x[int(r.refpos35)]==r.ref35
   dct[r.Index]=features(x,spots,r.bl,r.side,r.token)
 f=pd.DataFrame.from_dict(dct,orient='index').reindex(tr.index)
 tr=pd.concat([tr[['sha','n','bl','kind','prob','token','at1','final','early','changed','available','ref35','refpos35','near35','type']],f],axis=1)
 save(tr,'hidden.csv.gz')
 Path('more_sources.json').write_text(json.dumps(refs,indent=2))
 print('hidden',len(tr),'no prefix',tr.span.isna().sum())
if __name__=='__main__':
 if '--hidden' not in sys.argv:pairdata()
 hidden()

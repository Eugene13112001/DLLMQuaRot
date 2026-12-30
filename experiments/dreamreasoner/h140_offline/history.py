"""Unmodified native H115 control. Time is indexed by passes and block offsets, never by row alone."""
from local import *
import hashlib
f=Path('../h117_offline/input/events.csv')
assert hashlib.sha256(f.read_bytes()).hexdigest()=='1991f0301588eda9e7d530aa1221bf0820ca27d88d7378514dc192bb97404820'
raw=pd.read_csv(f)
a=raw[raw.primary==1].copy().sort_values(['tag','n'])
assert not a.duplicated(['tag','n']).any() and len(raw)==127987
a['order']=a.label>=2;a['value']=a.label%2==1
assert (a.order==(a.qpos!=a.bfpos)).all()
a['mode']=a['quant'];a['key']=a.tag
a['band']=pd.cut(a.block,[0,1024,4096,8192,16384,np.inf],right=False,labels=['0-1k','1-4k','4-8k','8-16k','16k+'])
assert a.band.notna().all()
a['anytoken']=a.value
for s in ('same','Pure','Mixed','token_only'):a[s]=a.kind==s
cols=['same','Pure','Mixed','token_only','order','value','strict_pure']
for col in cols:a[col]=a[col].astype(float)
g=a.groupby(['uid','mode','key','complete','band'],observed=True)
band=g[cols].mean().join(g.size().rename('checks')).reset_index()
save(band,'native_task_bands.csv.gz')
save(band.groupby(['mode','band'],observed=True)[cols].mean().join(band.groupby(['mode','band'],observed=True).size().rename('traces')).reset_index(),'native_bands.csv')
first=a.drop_duplicates('key')[['key','uid','mode','complete','length','kind','block','n']]
for s in ['order','value','Pure','Mixed','token_only','strict_pure']:
 part=a[a[s]==1].drop_duplicates('key').set_index('key')
 first['first_'+s]=first.key.map(part.n)
 first['block_'+s]=first.key.map(part.block)
first['sequence']=np.select([first.first_order<first.first_value,first.first_order>first.first_value,first.first_order==first.first_value,
    first.first_order.notna(),first.first_value.notna()],['order_first','token_first','same_step','only_order','only_value'],'neither')
save(first,'native_first.csv')
save(first.groupby(['mode','complete','sequence']).size().reset_index(name='n'),'native_sequence.csv')
# Conditional on reaching a later block, contrast two periods in the same trace.
rng=np.random.default_rng(14005)
tests=[]
for subset,b in [('all',a),('complete',a[a.complete==1]),('untied_BF',a[a.bf_tie==0])]:
 for m,d in b.groupby('mode'):
  for lo,hi in [(1024,4096),(4096,8192),(8192,16384),(16384,24576)]:
   aa=d[d.block<1024].groupby('uid')[cols].mean()
   bb=d[(d.block>=lo)&(d.block<hi)].groupby('uid')[cols].mean()
   ix=aa.index.intersection(bb.index)
   for c in cols:
    x,y=aa.loc[ix,c],bb.loc[ix,c]
    tests.append(dict(family=subset,subset=subset,mode=m,start=lo,stop=hi,metric=c,early=x.mean(),late=y.mean(),**mean_test(y-x,rng)))
save(holm(pd.DataFrame(tests)),'native_growth.csv')
a['next']=a.groupby('tag').kind.shift(-1)
a['dn']=a.groupby('tag').n.shift(-1)-a.n
a['db']=a.groupby('tag').block.shift(-1)-a.block
assert a.db.dropna().min()>=0 and a.dn.dropna().min()>0
rows=[];units=[]
for window,mask in [('next_check',a.dn>0),('next_pass',a.dn==1),('same_block',a.db==0),('next_block',a.db==32),('further',a.db>32)]:
 b=a.loc[mask,['uid','mode','kind','next','strict_pure']].copy()
 for cur in ['same','Pure','Mixed','token_only','strict_pure']:
  z=b[b.kind==cur] if cur!='strict_pure' else b[b.strict_pure==1]
  counts=z.groupby(['mode','uid','next']).size().unstack(fill_value=0).reindex(columns=['same','Pure','Mixed','token_only'],fill_value=0)
  denom=counts.sum(1)
  t=counts.div(denom,axis=0);t['order']=t.Pure+t.Mixed;t['value']=t.token_only+t.Mixed
  t['n']=denom;t['window']=window;t['current']=cur
  units.append(t.reset_index())
u=pd.concat(units,ignore_index=True)
save(u,'native_transitions_by_task.csv.gz')
trans=u.groupby(['mode','window','current'])
save(trans[['same','Pure','Mixed','token_only','order','value']].mean().join(trans.n.sum().rename('events')).join(trans.size().rename('tasks')).reset_index(),'native_transitions.csv')
for (m,w),g in u.groupby(['mode','window']):
 for cur in ['Pure','Mixed','token_only','strict_pure']:
  for nxt in ['Pure','Mixed','order','value','token_only']:
   t=g.pivot(index='uid',columns='current',values=nxt).reindex(columns=['same',cur]).dropna()
   rows.append(dict(mode=m,window=w,family='transition',current=cur,future=nxt,after_same=t.same.mean(),after_event=t[cur].mean(),**mean_test(t[cur]-t.same,rng)))
save(holm(pd.DataFrame(rows)),'native_transition_tests.csv')
print(first.groupby(['mode','sequence']).size().unstack())
print('native',len(a),len(first))

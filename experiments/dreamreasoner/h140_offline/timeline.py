"""Held-out H82-A event studies. No future inputs in the lead scores."""
from local import *
import hashlib
root=Path('../h112_offline')
refs={v[66:]:v[:64] for v in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
def get(f):
 p=root/f
 assert hashlib.sha256(p.read_bytes()).hexdigest()==refs[f]
 return p
s=pd.read_csv(get('observations.csv.gz'),usecols=['row','key','n','src','token','label','order'])
s=s[s.src=='H82'].copy().set_index('row')
for l in L:
 model=np.load(get('scores/A%d_both.npz'%l))
 pred=pd.DataFrame(model['scores'],index=model['idx'])
 s['value'+str(l)]=pred[4];s['order'+str(l)]=pred[5]
assert s.notna().all().all()
a=load()
a=a[(a.gate==1)&(a.src=='H82')].merge(s.drop(columns='src'),on=['key','n'],validate='1:1').sort_values(['key','n'])
assert len(a)==68625
a['category']=np.array(['clean','token_only','Pure','Mixed'])[a.label]
a['event_no']=a.groupby('key').cumcount()
a['first_change']=a.label.ne(0)&a.label.ne(0).groupby(a.key).cumsum().eq(1)
a['first_order']=a.order.eq(1)&a.order.groupby(a.key).cumsum().eq(1)
a['since_order']=a.event_no-a.key.map(a[a.first_order].set_index('key').event_no)
a['since_change']=a.event_no-a.key.map(a[a.first_change].set_index('key').event_no)
a['was']=a.groupby('key').label.shift()
a['lag']=a.groupby('key').n.diff()
a['blockgap']=a.groupby('key').block.diff()
a['was2']=a.groupby('key').label.shift(2)
assert (a.H82swap[a.label==0]==0).all()
for l in L:
 a['gapscore'+str(l)]=a['both_dir'+str(l)]+a['both_base'+str(l)]-a.gap
names=['value','order','both_dir','gapscore']
scores=[v+str(l) for v in names for l in L]
cols=['uid','key','mode','n','block','step','category','label','order','token','strict','H82swap','event_no','first_order','first_change','since_order','since_change','was','was2','lag','blockgap','prefix','edit','result','clean','is_tie','gap','err']
save(a[cols+scores],'timeline.csv.gz')
# Describe the first observed divergence and the two checks either side, all anchors retained.
parts=[]
for anchor,bit in [('since_order','first_order'),('since_change','first_change')]:
 b=a[a[anchor].between(-3,3)].copy()
 b['anchor_kind']=b.key.map(a[a[bit]].set_index('key').category)
 b['anchor']=anchor;b['offset']=b[anchor]
 b['n_rel']=b.n-b.key.map(a[a[bit]].set_index('key').n)
 parts.append(b)
f=pd.concat(parts)
fields=['mode','anchor','anchor_kind','offset']
mean=f.groupby(fields)[['n_rel','order','token','gap','err','H82swap']+scores].mean().join(f.groupby(fields).size().rename('tasks')).reset_index()
save(mean,'first_windows.csv')
rng=np.random.default_rng(14007)
units=[]
for (m,uid),g in a.groupby(['mode','uid']):
 labels=g.label.to_numpy();prior=g.was.eq(0).to_numpy();prior2=g.was2.eq(0).to_numpy()
 both=prior&prior2;near=prior & g.lag.eq(1).to_numpy()
 now=g[scores].to_numpy()
 lag=np.roll(now,1,axis=0);lag2=np.roll(now,2,axis=0)
 # All comparisons require at least one case and one clean control within the task.
 for view,sel,x in [('now',np.ones(len(g),bool),now),('current_after_clean',prior,now),('previous_clean',prior,lag),
               ('previous_pass_clean',near,lag),('previous_clean_same_block',prior&g.blockgap.eq(0).to_numpy(),lag),
               ('two_clean_slope',both,lag-lag2),('pre_first',prior&g.since_change.le(0).to_numpy(),lag),
               ('previous_clean_next_block',prior&g.blockgap.eq(32).to_numpy(),lag)]:
  for c,kind in [(1,'token_only'),(2,'Pure'),(3,'Mixed'),(4,'strict_Pure')]:
   mask=sel & ((labels==min(c,2 if c==4 else c))|(labels==0))
   if c==4:mask &= g.strict.eq(1).to_numpy()
   y=labels[mask]!=0;p=y.sum();n=len(y)-p
   if min(p,n)==0:continue
   ranks=rankdata(x[mask],axis=0)
   auc=(ranks[y].sum(0)-p*(p+1)*.5)/(p*n)
   row=dict(uid=uid,mode=m,view=view,kind=kind,cases=p,controls=n)
   row.update(dict(zip(scores,auc)))
   units.append(row)
u=pd.DataFrame(units)
save(u,'lead_tasks.csv.gz')
tests=[]
for (view,m,kind),b in u.groupby(['view','mode','kind']):
 for feat in names:
  for l in L:
   y=b[feat+str(l)]
   tests.append(dict(family=view,view=view,mode=m,kind=kind,feature=feat,layer=l,cases=b.cases.sum(),controls=b.controls.sum(),
     auc=y.mean(),**mean_test(y-.5,rng)))
t=holm(pd.DataFrame(tests))
save(t,'lead_tests.csv')
print(t.query("view in ['now','previous_clean','two_clean_slope','pre_first'] and layer==35 and feature in ['value','both_dir'] and kind!='strict_Pure'")[['view','mode','kind','feature','tasks','auc','holm']].round(5).to_string(index=False))

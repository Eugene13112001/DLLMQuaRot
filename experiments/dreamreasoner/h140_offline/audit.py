"""Independent checks for H140 temporal extension and fully separated local negatives."""
from local import *
import hashlib,gzip,orjson,json
assert json.loads(Path('validation.json').read_text())['verified']
rng=np.random.default_rng(14009)
a=load();t=pd.read_csv('timeline.csv.gz')
assert len(t)==68625
assert (t.order==(t.label>=2)).all()
assert t[t.label.eq(0)].H82swap.sum()==0
assert not t.duplicated(['key','n']).any()
u=pd.read_csv('lead_tasks.csv.gz')
l=pd.read_csv('lead_tests.csv')
for r in u[u.view=='previous_clean'].sample(n=65,random_state=10).itertuples():
 g=t[(t.uid==r.uid)&(t['mode']==r.mode)]
 sel=g.label.shift().eq(0)
 pos=g.category.eq('Pure' if r.kind=='strict_Pure' else r.kind)
 if r.kind=='strict_Pure':sel &= g.strict.eq(1)
 x=g.both_dir35.shift()
 d=x[sel&pos].to_numpy()[:,None]-x[sel&g.label.eq(0)].to_numpy()
 assert np.isclose(((d>0)+.5*(d==0)).mean(),r.both_dir35)
e=pd.read_csv('sites.csv.gz')
s=e[(e.src=='H82') & (e.lag==1)&(e.old_edit==0)&e.tie_free&(e.kind=='Pure')]
assert (s.prior_same_order==(s.q_cross^s.bf_cross)).all()
assert s.new_order_without_new_values.sum()==177
assert len(s)==554
mot=pd.read_csv('motion.csv.gz')
assert len(mot)==len(e[(e.lag==1)&(e.old_edit==0)]) and mot.available.sum()==2064
assert np.isfinite(mot[mot.available==1].filter(regex='^proj').values).all()
raw=pd.read_csv('../h117_offline/input/events.csv')
assert len(raw)==127987
native=raw[raw.primary==1]
assert (native.groupby(['quant','uid']).tag.nunique()==1).all()
assert native.tag.nunique()==1132
b=pd.read_csv('paired_period_tests.csv')
for lo,hi,period in [(1024,4096,'1-4k'),(4096,8192,'4-8k'),(8192,16384,'8-16k')]:
 tbl=native[(native.block<1024)|native.block.between(lo,hi-1)].copy()
 tbl['late']=tbl.block>=lo
 for label,metric in [(2,'Pure'),(3,'Mixed'),(1,'token_only')]:
  c=tbl.label.eq(label).groupby([tbl.uid,tbl['quant'],tbl.late]).mean().unstack([1,2]).dropna()
  dx=(c['Q'][True]-c['Q'][False])-(c['K'][True]-c['K'][False])
  r=b[(b.scope=='all')&(b['mode']=='Q-K')&(b.period==period)&(b.metric==metric)].iloc[0]
  assert r.tasks==len(c) and abs(dx.mean()-r['mean'])<1e-8
lm=pd.read_csv('h17_landmarks.csv')
for r in pd.read_csv('routes.csv').itertuples():
 z=lm[(lm['mode']==r.mode)&(lm.edit if r.family=='edit' else lm.ordinal.eq(0))]
 assert len(z)==r.n and z.uid.is_unique
 assert r.correct==z.native.sum()+r.fixed_kept-r.spoiled_kept
 assert r.net_vs_h17==r.avoided_losses-r.missed_fixes==r.correct-z.h17.sum()
case=[]
for line in gzip.open('../h96_offline/H82.jsonl.gz'):
 if b'omni/3903' not in line:continue
 r=orjson.loads(line)
 if r['mode']=='K' and r['n'] in (113,114):
  for pos in (25,15):
   i=r['pos'].index(pos)
   case.append(dict(uid=r['uid'],n=r['n'],position=pos,k4_id=r['tok'][i],bf_id=r['teacher_tok'][i],k4_p=r['probs'][i],bf_p=r['teacher'][i]))
assert len(case)==4 and all(r['k4_id']==r['bf_id'] for r in case)
save(case,'omni3903.csv')
# Clean controls, excluding the token-only group.
rows=[]
for (m,uid),g in a[a.src=='H82'].merge(t[['key','n','category']],on=['key','n'],validate='1:1').groupby(['mode','uid']):
 z=[];names=[]
 for j in L:
  bs=g[f'both_base{j}']-g.gap
  ds=g[f'both_dir{j}']
  z.extend([bs,bs+ds,ds])
 for category in ['Mixed','Pure','token_only']:
  y=g.category.eq(category).values;sel=y | g.category.eq('clean').values;p=y.sum();n=sel.sum()-p
  if not p or not n:continue
  auc=((rankdata(np.stack(z,axis=1)[sel],axis=0)[y[sel]].sum(0)-p*(p+1)/2)/(n*p)).reshape(4,3)
  for j,l0 in enumerate(L):
   rows.append(dict(mode=m,uid=uid,layer=l0,kind=category,base=auc[j,0],full=auc[j,1],direction=auc[j,2]))
units=pd.DataFrame(rows);save(units,'clean_tasks.csv.gz')
tests=[]
for (m,kind,j),b in units.groupby(['mode','kind','layer']):
 ref=l[(l.view=='now')&(l['mode']==m)&(l.kind==kind)&(l.layer==j)&(l.feature=='gapscore')].iloc[0]
 assert abs(ref.auc-b.full.mean())<1e-7
 tests.append(dict(family='all_clean',mode=m,kind=kind,layer=j,base=b.base.mean(),full=b.full.mean(),direction=b.direction.mean(),**mean_test(b.full-b.base,rng)))
res=holm(pd.DataFrame(tests));save(res,'clean_tests.csv')
print(res[res.layer==35].round(5).to_string(index=False))
rep=dict(verified=True,h115_rows=len(raw),native_rows=len(native),native=len(set(native.tag)),matched_dynamics=9,verified_lag_auc=65,
         matched_moves=int(mot.available.sum()),h82_pure_adjacent=len(s),stable_new=int(s.new_order_without_new_values.sum()),routes_checked=36)
Path('audit.json').write_text(json.dumps(rep,indent=2));print(rep)

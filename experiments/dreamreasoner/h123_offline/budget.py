from pathlib import Path
import pandas as pd,numpy as np,orjson as js,os,hashlib
from collections import defaultdict
os.chdir(Path(__file__).parent)
def read(n):return pd.read_csv(n,low_memory=False)
def save(t,name):t.to_csv('results/'+name,index=False)
iv=read('input/traces.csv').set_index('key')
assert len(iv)==2922 and iv.index.is_unique
g=read('input/gates.csv.gz')
assert len(g)==iv.events.sum()
for col in ['src','platform','mode','uid','complete','length']:g[col]=g.key.map(iv[col])
assert len(g[g.src=='H115'])==127987
assert not g.duplicated(['key','n']).any()
print('events',len(g),'states',g.state.nunique(),'unique paths',iv.path.nunique())
print(g.groupby('src').size())
u=read('results/observed.csv.gz')
v=read('input/arms.csv')
fixed={}
for a in v[v.arm.isin(['C','E'])].itertuples():
 fixed[a.fid+'_'+a.arm,a.fork]=(a.pos,a.arm)
# H31 rewinds have a different continuation policy and cannot serve as controls.
g['eligible']=g.src.ne('H31')&g.complete.eq(1)&g.block.ge(32)&g.conf.le(.60)&g.gapq.le(.020000001)&g.block.lt(24576)
loc=g.set_index(['key','n']).state
def state(k,n):return [loc.get(pair,'') for pair in zip(k,n)]
u['left_hash']=state(u.left,u.ln);u['right_hash']=state(u.right,u.rn)
u['exact']=(u.left_hash==u.right_hash)&u.left_hash.ne('')
print('path match',u[u.primary].groupby('source').exact.agg(['size','sum']))
save(u[['id','fid','source','primary','mode','uid','ref','kind','left_hash','right_hash','exact']],'path_audit.csv.gz')
# Candidate pool requires an observed teacher, an unambiguous alternative and a full base trace.
t=g[g.eligible&g.kind.ne('missing')].copy()
conflicts=t.groupby('state')[['bf','kind']].nunique().max(axis=1).gt(1)
bad=set(conflicts[conflicts].index)
save(t[t.state.isin(bad)],'conflicts.csv.gz')
t=t[t.kind.isin(['Pure','Mixed'])&~t.state.isin(bad)]
t=t[t.block+t[['A','bf']].max(axis=1)<24576].copy()
t['flag115']=t.src.eq('H115')
t['training']=t.uid.str.startswith('train/')
sel=t.sort_values(['flag115','key'],ascending=[False,True]).drop_duplicates('state').copy()
sel['B']=sel.bf
# Add alternatives from H122. These are separate budgets; never sum across cohorts.
strict=u[u.primary&u.source.isin(['historical','H104','H94'])&u.local_leader_A&u.right_hash.ne('')].copy()
anchor=g.set_index(['key','n']).loc[list(zip(strict.right,strict.rn))].reset_index()
anchor['B']=strict.B.to_numpy();anchor['kind']=strict.kind.to_numpy();anchor['ref']=strict.ref.to_numpy()
anchor['origin']=strict.source.to_numpy();anchor['fid']=strict.fid.to_numpy()
anchor['flag115']=False;anchor['training']=False
anchor=anchor[anchor.A!=anchor.B]
assert not anchor.duplicated(['origin','state','B']).any()
print('teacher',len(sel),'conflicts',len(bad),'anchors',len(anchor))
wanted=defaultdict(set)
for frame in (sel,anchor):
 for st,b in zip(frame.state,frame.B):wanted[st].add(b)
evidence=defaultdict(dict);conflict=set()
for r in g[g.state.isin(wanted)&g.complete.eq(1)&g.src.ne('H31')].itertuples():
 if r.later and (r.key,r.n) not in fixed:continue
 for b in wanted[r.state]:
  if r.chosen not in (r.A,b):continue
  arm='A' if r.chosen==r.A else 'B';i=b if arm=='A' else r.A
  old,end,when=next(o[1:] for o in js.loads(r.values) if o[0]==i)
  if when<=r.n:continue
  k=(r.state,b)
  def add(role):
   sig=(end,iv.at[r.key,'path'])
   if role in evidence[k] and evidence[k][role][1]!=sig:conflict.add(k)
   else:evidence[k][role]=(r.key,sig)
  if r.later==0:
   add(arm)
   if old==end:add('E' if arm=='A' else 'C')
  elif fixed.get((r.key,r.n))==(i,('E' if arm=='A' else 'C')):
   assert old==end
   add('E' if arm=='A' else 'C')
print('continuation conflicts',len(conflict))
def mark(d):
 d=d.copy().reset_index(drop=True)
 keys=list(zip(d.state,d.B))
 d['ambiguous']=[k in conflict for k in keys]
 for arm in 'ABCE':
  d[arm+'_src']=[evidence[k].get(arm,('',))[0] if k not in conflict else '' for k in keys]
 for a,n in [('A','E'),('B','C')]:
  d[a+'_cost']=d[a+'_src'].eq('').astype(int)
  d[n+'_cost']=np.select([d[n+'_src'].ne(''),d[a+'_cost'].eq(0)],[0,1],default=-1)
 d['minimum']=d[[i+'_cost' for i in 'ABCE']].clip(lower=0).sum(axis=1)
 d['maximum']=d[[i+'_cost' for i in 'ABCE']].abs().sum(axis=1)
 d['pre_risk']=np.where(d.conf<=.30,'high','lower')
 d['bench']=d.uid.str.split('/').str[0]
 d['lottery']=[hashlib.sha256(('12301/'+s).encode()).hexdigest()[:16] for s in d.state]
 return d.drop(columns=['values'])
a=mark(sel);b=mark(anchor)
save(a,'plan_all.csv.gz');save(b,'plan_historical.csv.gz')
# Budget per fork, no sharing missing base generations on divergent prefixes.
out=[]
def budget(label,d,write=False):
 if write:save(d,'plan_'+label+'.csv')
 for mode,y in [('all',d),*d.groupby('mode')]:
  for kind,x in [('all',y),*y.groupby('kind')]:
   row=dict(sample=label,mode=mode,kind=kind,tasks=x.uid.nunique(),forks=len(x),complete4=(x.maximum==0).sum(),ambiguous=x.ambiguous.sum(),minimum=x.minimum.sum(),maximum=x.maximum.sum())
   for j in 'ABCE':
    for k,i in [('reuse',0),('need',1),('conditional',-1)]:row[j+'_'+k]=(x[j+'_cost']==i).sum()
   out.append(row)
budget('all_BF',a)
budget('after_edits',a[a.prior>0])
native=a[a.prior.eq(0)]
budget('native',native)
budget('native_known_A',native[native.A_cost.eq(0)])
for scope,r in [('115',a[a.flag115]),('training',a[a.training]),('all_known_AB',a[(a.A_cost+a.B_cost)==0])]:
 budget(scope,r)
for origin,d in b.groupby('origin'):
 budget(origin,d)
 budget(origin+'_restore',d[d.ref=='B'])
 budget(origin+'_known_AB',d[(d.A_cost+d.B_cost)==0])
# Independent of outcome and post-action events: selection by native H115 preconditions only.
base=a[a.flag115].sort_values('lottery')
assert base.prior.eq(0).all()
def design(base,label,groups):
 x=base.drop_duplicates(['uid','mode']+groups)
 x=x[x.groupby(['uid']+groups)['mode'].transform('nunique')==2]
 budget(label,x,True)
 return x
paired=design(base,'paired115',[])
design(base,'paired115_type',['kind'])
d=design(base,'paired115_strata',['kind','pre_risk'])
for kind in ['Pure','Mixed']:
 x=d[d.kind==kind]
 y=x[x.groupby('uid').pre_risk.transform('nunique')==2]
 budget('balanced_'+kind,y,True)
# Exclude all IDs already in alternative branch analyses, then cap at 24/stratum.
old=set(u.uid)
x=d[~d.uid.isin(old)].copy()
x['draw']=[hashlib.sha256(('12302/'+uid).encode()).hexdigest() for uid in x.uid]
x=x.sort_values('draw')
p=x[x.groupby(['kind','pre_risk'])['draw'].rank(method='dense')<=24]
budget('pilot',p,True)
save(p.groupby(['kind','pre_risk','mode']).agg(forks=('state','size'),minimum=('minimum','sum'),maximum=('maximum','sum')).reset_index(),'pilot_strata.csv')
s=pd.DataFrame(out);save(s,'budget.csv')
print(s[(s['mode']=='all')&(s.kind=='all')].to_string(index=False))
save(g.groupby(['src','mode','kind','eligible']).size().reset_index(name='rows'),'coverage.csv')
save(a.groupby(['bench','platform','mode','kind','flag115','training']).agg(forks=('state','size'),minimum=('minimum','sum'),maximum=('maximum','sum')).reset_index(),'inventory.csv')

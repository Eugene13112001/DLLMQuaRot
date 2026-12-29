from pathlib import Path
import pandas as pd,numpy as np,orjson as js,os,zipfile,hashlib
os.chdir(Path(__file__).parent)
def read(k):return pd.read_csv(k,low_memory=False)
def save(t,name):t.to_csv('results/'+name+'.csv',index=False)
u=read('results/observed.csv.gz')
s=read('input/sources.csv')
t=read('results/quartets.csv')
special=set(s.loc[s.src.isin(['H94','H104']),'key'])
g=pd.concat([d[d.key.isin(special)] for d in pd.read_csv('input/gates.csv.gz',chunksize=50000)]).merge(s[['key','fork']],on='key')
g=g[g.n==g.fork].set_index('key')
assert len(g)==len(special)==279
for i in 'ABCE':
 t[i+'_path']=(t.fid+'_'+i).map(g.state)
t['AB_exact']=t.A_path==t.B_path
t['BC_exact']=t.B_path==t.C_path
t['AE_exact']=t.A_path==t.E_path
t['all_exact']=t.AB_exact&t.BC_exact&t.AE_exact
print(t[['AB_exact','AE_exact','BC_exact','all_exact']].sum())
assert t.AB_exact.equals(t.history_exact)
save(t[['fid','uid','mode','kind','ref','AB_exact','AE_exact','BC_exact','all_exact','A_path','B_path','C_path','E_path']],'H94_paths')
plan=u[u.source=='H104'].copy()
assert plan.single.all() and len(plan)==65
assert np.array_equal(plan.left.map(g.state),plan.right.map(g.state))
out=[]
def totals(name,d):
 for mode,y in [('all',d),*d.groupby('mode')]:
  for kind,x in [('all',y),*y.groupby('kind')]:
   out.append(dict(set=name,mode=mode,kind=kind,n=len(x),tasks=x.uid.nunique(),E=x.revision_A.sum(),C=x.revision_B.sum(),both_noop=(x.pattern=='stable').sum(),need=x.revision_A.sum()+x.revision_B.sum()))
totals('H104',plan)
totals('H104_BF',plan[plan.ref=='B'])
totals('H104_leader_BF',plan[plan.local_leader_A&plan.ref.eq('B')])
save(pd.DataFrame(out),'H104_budget')
r=plan[['fid','uid','mode','kind','ref','local_leader_A','left','right','ln','rn','A','B','A_initial','B_initial','A_natural','B_natural','revision_A','revision_B','pattern']].copy()
r['new_E']=r.revision_A;r['new_C']=r.revision_B
r['hash']=plan.left.map(g.state)
save(r,'H104_jobs')
k,=set(g.index)-set(plan.left)-set(plan.right)-{f+'_'+a for f in t.fid for a in 'ABCE'}
x=g.loc[k];p=Path('input/unpaired.json')
if not p.exists():
 z=zipfile.ZipFile('../h106_offline/h104_snapshot.zip')
 a=next(j for j in js.loads(z.read('index.json')) if j['job']==k[:-2] and j['arm']=='A')
 p.write_bytes(js.dumps(a))
a=js.loads(p.read_bytes());assert x.chosen==a['A'] and not x.later and x.n==a['n']
_,old,final,at=next(v for v in js.loads(x['values']) if v[0]==a['B'])
assert at>x.n
print('unpaired',k,a['ppu_q'],a['ppu_bf'],x.chosen,a['B'],old,final)
save(pd.DataFrame([dict(key=k,state=x.state,A=x.chosen,B=a['B'],need_B=1,need_E=int(old!=final),conditional_C=1)]),'unpaired')
# Matched subset. No reference to accuracy, branch sensitivity or future revisions in selection.
d=read('results/plan_paired115_strata.csv')
d=d[~d.uid.isin(u.uid)].copy()
v=d[d.groupby('uid').state.transform('size')==8].copy()
v['draw']=[hashlib.sha256(('12303/'+uid).encode()).hexdigest() for uid in v.uid]
v=v.sort_values(['draw','kind','pre_risk','mode'])
save(v,'fully_matched')
pilot=v[v.groupby('bench').draw.rank(method='dense')<=12].copy()
assert len(pilot)==192 and pilot.uid.nunique()==24
save(pilot,'matched24')
stats=[]
for name,r in [('pool',v),('matched24',pilot)]:
 for mode,y in [('all',r),*r.groupby('mode')]:
  for kind,x in [('all',y),*y.groupby('kind')]:
   stats.append(dict(set=name,mode=mode,kind=kind,tasks=x.uid.nunique(),n=len(x),ambiguous=x.ambiguous.sum(),A=x.A_cost.sum(),B=x.B_cost.sum(),E=x.E_cost.eq(1).sum(),C=x.C_cost.eq(1).sum(),conditional_C=x.C_cost.eq(-1).sum(),conditional_E=x.E_cost.eq(-1).sum(),minimum=x.minimum.sum(),maximum=x.maximum.sum()))
save(pd.DataFrame(stats),'matched_budget')
print(pd.DataFrame(stats).to_string(index=False))
print(pd.DataFrame(out).query("mode=='all'").to_string(index=False))
print(t[t.all_exact].groupby(['ref','kind'])[['A_score','B_score','C_score','E_score']].sum())

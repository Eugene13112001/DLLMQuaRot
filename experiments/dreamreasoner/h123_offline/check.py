from pathlib import Path
import pandas as pd,numpy as np,orjson as js,os,sys,hashlib,platform,scipy,math
os.chdir(Path(__file__).parent)
def read(k):return pd.read_csv('results/'+k,low_memory=False)
def save(t,name):t.to_csv('results/'+name+'.csv',index=False)
v=read('H94_paths.csv')
t=read('quartets.csv')
v=v.merge(t[['fid','revision_A','revision_B','ln','rn','A','B','prior1','left','right']],on='fid',validate='1:1')
assert len(v)==37 and v.BC_exact.all() and v.all_exact.sum()==21
v['A_needed']=(~v.AB_exact).astype(int)
v['E_conditional']=(v.E_path!=v.B_path).astype(int)
assert (v.E_conditional<=v.A_needed).all()
assert v.loc[v.E_conditional==1,'revision_A'].eq(0).all()
v['min']=v.A_needed;v['max']=v.A_needed+v.E_conditional
save(v,'H94_repair')
print(v.groupby(['mode','ref','kind'])[['min','max']].sum())
# Direct budget with a fixed, already recorded H94 reference route (does not discard on other archive variants).
# Historical variants with different complete paths are not pooled.
h=read('observed.csv.gz');h=h[h.primary&(h.source=='historical')].copy()
assert len(h)==1588 and h.uid.nunique()==107
uu=h[h.ref.eq('B')].copy()
audit=read('path_audit.csv.gz')
assert audit.id.is_unique
uu=uu.merge(audit[['id','exact']],on='id',validate='1:1')
summary=[]
for label,d in [('all',uu),('full_path',uu[uu.exact]),('no_more_edits128',uu[uu.free.ge(128)]),('single',uu[uu.single.eq(1)])]:
 for k,x in d.groupby(['mode','kind','revision_B']):
  summary.append(dict(group=label,mode=k[0],kind=k[1],revision=k[2],n=len(x),tasks=x.uid.nunique(),div=int(x.persist128.sum()),valid=x.persist128.count(),graded=x.delta.count(),fix=(x.delta==1).sum(),loss=(x.delta==-1).sum()))
save(pd.DataFrame(summary),'revision_effect')
stats=read('tests.csv')
p=read('per_task.csv')
b=np.load('results/bootstrap.npz')
for r in stats.itertuples():
 vals=p.loc[p.test==r.test,'value'].values
 assert len(vals)==r.n
 if r.n:assert abs(vals.mean()-r.effect)<1e-10
 if r.test in b:assert np.allclose(np.quantile(b[r.test],[.025,.975]),[r.lo,r.hi],atol=2.e-6)
 if r.family in ['history_main','mechanism']:
  if r.family=='history_main':
   _,_,m,k=r.scope.split('_')
   x=uu[(uu['mode']==m)&(uu.kind==k)]
   g=x.pivot_table(index='uid',columns='revision_B',values=r.metric[11:],aggfunc='mean').dropna()
   delta=(g[1]-g[0]).to_numpy()
  else:
   x=t if r.scope=='all_all' else t[t.ref=='B']
   if r.scope=='Pure_B_all':x=x[x.kind=='Pure']
   d1=x.B_score-x.C_score;d0=x.A_score-x.E_score
   delta={'B_C':d1,'A_E':d0,'interaction':d1-d0}[r.metric].groupby(x.uid).mean().values
  assert np.allclose(delta,vals)
  a=delta[abs(delta)>1e-10]
  if len(a)<=17:
   perm=np.array([0.])
   for x in a:perm=np.r_[perm-x,perm+x]
   assert abs((abs(perm)>=abs(a.sum())-1.e-10).mean()-r.p)<1e-10
for _,g in stats.groupby('family'):
 pv=sorted(g.p.fillna(1))
 for r in g.dropna(subset=['p']).itertuples():
  assert abs(min(1,max(val*(len(g)-i) for i,val in enumerate(pv) if val<=r.p))-r.holm)<1.e-8
plan=read('plan_all.csv.gz')
assert plan.state.is_unique
s=read('budget.csv')
assert (s.minimum==s.A_need+s.B_need+s.C_need+s.E_need).all()
assert (s.maximum==s.minimum+s.C_conditional+s.E_conditional).all()
assert (s.forks*4==s.maximum+s.A_reuse+s.B_reuse+s.C_reuse+s.E_reuse).all()
pilot=read('matched24.csv');wide=read('fully_matched.csv')
for a in [pilot,wide]:
 assert a.groupby('uid').size().eq(8).all() and not a.duplicated(['uid','mode','kind','pre_risk']).any()
 assert a.A_cost.eq(0).all() and a.B_cost.eq(1).all() and a.C_cost.eq(-1).all() and a.prior.eq(0).all()
 assert not set(a.uid)&set(read('observed.csv.gz').uid)
 assert not a.ambiguous.any()
assert pilot.groupby('bench').uid.nunique().to_dict()=={'lcb':12,'omni':12}
d=read('H104_jobs.csv')
assert len(d)==65 and d.new_C.sum()+d.new_E.sum()==55 and d.hash.is_unique
assert (d.new_C==(d.B_initial!=d.B_natural)).all() and (d.new_E==(d.A_initial!=d.A_natural)).all()
# Check every H115 no-op in the selected plans using natural token decisions. Store the replay keys and original IDs.
ix=wide.set_index('state')
refs=[]
for block in pd.read_csv('input/gates.csv.gz',chunksize=40000):
 for row in block[block.state.isin(ix.index)].itertuples():
  r=ix.loc[row.state]
  if r.key!=row.key:continue
  assert row.A==row.chosen==r.A and row.bf==r.B and row.later==row.prior==0
  vals={m[0]:m[1:] for m in js.loads(row.values)}
  old,new,n=vals[row.bf]
  assert n>row.n and (old!=new)==r.E_cost
  refs.append(dict(state=row.state,tag=row.key[4:],uid=r.uid,mode=r['mode'],kind=r.kind,pre_risk=r.pre_risk,n=row.n,block=row.block,step=row.step,A=row.A,B=row.bf,force_C_token=vals[row.A][0],force_E_token=old,natural_in_A=new,need_E=r.E_cost,need_B=1,C_if_changed=1,matched24=row.state in set(pilot.state)))
refs=pd.DataFrame(refs)
assert len(refs)==refs.state.nunique()==len(wide)
save(refs,'replay_keys')
audit=dict(traces=len(pd.read_csv('input/traces.csv')),hist=len(h),BF_B=len(uu),strict_h94=int(v.all_exact.sum()),h104=len(d),all_states=len(plan),tests=len(stats),estimable=int(stats.p.count()),verified_replay_keys=len(refs),software=[sys.version,platform.platform(),np.__version__,pd.__version__,scipy.__version__,js.__version__])
Path('verification.json').write_bytes(js.dumps(audit,option=js.OPT_INDENT_2))
print('OK',audit)

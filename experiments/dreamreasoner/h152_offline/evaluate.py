from prepare import *
from scipy.stats import rankdata
from collections import Counter
s=pd.read_csv('states.csv.gz')
p=pd.read_csv('predictions.csv.gz')
f=pd.read_csv('features.csv.gz')
t=pd.concat([s,p.iloc[:,8:]],axis=1).copy()
assert p.state.equals(s.state)
t['earlier']=np.sign(t.A-t.B)
t['oracle']=t.target
t['baseline_B']=1
t['baseline_A']=-1
t['closer_A']=(t.a_written==t.bf_a).astype(int)-(t.a_initial==t.bf_a).astype(int)
t['closer_B']=(t.b_written==t.bf_b).astype(int)-(t.b_initial==t.bf_b).astype(int)
t['bf_gain']=t.closer_A-t.closer_B
t['z']=t.direction_context_transfer
t['any_change']=t.a_changed|t.b_changed
t['mutual']=t.a_changed&t.b_changed
t['asymmetric']=t.target.abs()
t['answer']=t.delta
t['direction']=t.target
t['later_only']=((t.firstA+t.firstB==0)&(t.any_change==1)).astype(int)
t['pair_gain']=t.target*(t.z>0)
t['answer_gain']=t.delta*(t.z>0)
m=t[t.conflict].copy()
groups={'main':m,'all':t,'strict':m[m.strict],'one_edit':m[m.no_follow],'top2':m[m.top_two],
 'top2_strict':m[m.top_two&m.strict],'hidden':m[m.slot>=0],'outside_aime':m[~m.uid.str.startswith('aime/')],
 'aime':m[m.uid.str.startswith('aime/')],'same_block':m[m.local==0],'changed_block':m[m.local==1],
 'Q':m[m['mode']=='Q'],'K':m[m['mode']=='K'],'Pure':m[m.kind=='Pure'],'Mixed':m[m.kind=='Mixed']}
for (q,k),g in m.groupby(['mode','kind']):groups[q+'_'+k]=g
for k,g in m.groupby('route'):groups['route_'+k]=g
rng=np.random.default_rng(152001)
def cluster(x,v):
 # State-weighted ratios, resample entire task IDs, including both quantizers.
 idx=pd.factorize(x.uid)[0]
 n=np.bincount(idx)
 a=np.bincount(idx,weights=np.asarray(v,float))
 tot=int(a.sum())
 if len(a)<3:return {}
 boot=[]
 for _ in range(10):
  j=rng.integers(len(a),size=(1000,len(a)))
  boot.extend(a[j].sum(1)/n[j].sum(1))
 lo,hi=np.quantile(boot,[.025,.975])
 weights=Counter({0:1})
 for k in a.astype(int):
  if k:
   w=Counter()
   for value,num in weights.items():
    w[value-k]+=num;w[value+k]+=num
   weights=w
 prob=sum(c for k,c in weights.items() if abs(k)>=abs(tot))/sum(weights.values())
 return dict(low=lo,high=hi,p=prob,active_tasks=int(np.count_nonzero(a)))
def auc(x,y):
 y=np.array(y)>0
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def holm(rows):
 df=pd.DataFrame(rows)
 for fam,g in df.groupby('family'):
  v=g.p.fillna(1).sort_values()
  df.loc[v.index,'holm']=np.minimum(1,np.maximum.accumulate(v.values*np.arange(len(v),0,-1)))
 return df
counts=[];stats=[];policy=[];paths=[];tests=[]
for label,g in groups.items():
 for cat,u in [('total',g),*list(g.groupby('route'))]:
  counts.append(dict(sample=label,route=cat,n=len(u),tasks=u.uid.nunique(),**{k:int(u[k].sum()) for k in ['a_changed','b_changed','third','firstA','firstB','later_only','local','strict','no_follow','bf_gain']},
   graded=u.delta.count(),fixed=(u.delta>0).sum(),spoiled=(u.delta<0).sum(),net=u.delta.sum(),bf_better=(u.bf_gain>0).sum(),bf_worse=(u.bf_gain<0).sum()))
 for (i,j),u in g.groupby(['firstA','firstB']):
  paths.append(dict(sample=label,firstA=i,firstB=j,n=len(u),third=u.third.sum(),**u.route.value_counts().to_dict()))
 for name in ['baseline_A','baseline_B','earlier','oracle','z','direction_confidence_transfer','direction_context_pooled','direction_hidden_transfer','answer_context_transfer']:
  u=g[g[name].notna()]
  choose=u[name]>0
  gains=choose*u.target
  a=u.delta*choose
  policy.append(dict(sample=label,rule=name,n=len(u),chooseB=choose.sum(),graded=u.delta.count(),switched_graded=choose[u.delta.notna()].sum(),
    changed_A=u.b_changed.sum(),changed_B=u.a_changed.sum(),changed_rule=u.b_changed.sum()-gains.sum(),saved=(gains>0).sum(),introduced=(gains<0).sum(),
    baseline=u.goldA[u.delta.notna()].sum(),fixed=(a>0).sum(),spoiled=(a<0).sum(),net=a.sum(),vs_B=(a-u.delta).sum(),bf_gain=(choose*u.bf_gain).sum()))
 for key in [k for k in p.columns if k.endswith(('transfer','pooled'))]+['earlier']:
  target='any_change' if key.startswith('any_change_') else key.split('_')[0] if key!='earlier' else 'direction'
  u=g[g[key].notna()&g[target].notna()]
  if target in ('direction','answer'):u=u[u[target]!=0]
  if u.empty:continue
  y=u[target]>0
  stats.append(dict(sample=label,key=key,n=len(u),tasks=u.uid.nunique(),positive=y.sum(),auc=auc(u[key],y),
    hits=((u[key]>0)==y).sum(),rate=((u[key]>0)==y).mean()))
 if label in ['main','strict','top2','Q','K','Pure','Mixed','Q_Pure','K_Pure','Q_Mixed','K_Mixed','hidden','outside_aime','changed_block','same_block']:
  for k in ['local_vs_A','local_vs_B','answer_vs_A','answer_vs_B','local_vs_earlier','accuracy_vs_half','answer_if_oracle']:
   u=g if 'answer' not in k else g.dropna(subset=['delta'])
   if k=='accuracy_vs_half':u=u[u.target!=0]
   val={'local_vs_A':u.pair_gain,'local_vs_B':u.pair_gain-u.target,'answer_vs_A':u.answer_gain,'answer_vs_B':u.answer_gain-u.delta,
    'accuracy_vs_half':np.where((u.z>0)==(u.target>0),1,-1),'local_vs_earlier':u.pair_gain-u.target*(u.earlier>0),
    'answer_if_oracle':u.delta*(u.target>0)}[k]
   tests.append(dict(family='main' if label=='main' else 'subsets',sample=label,test=k,n=len(u),tasks=u.uid.nunique(),
      total=val.sum(),mean=val.mean() if len(val) else np.nan,**cluster(u,val)))
save(holm(tests),'tests.csv');save(stats,'metrics.csv');save(counts,'counts.csv');save(policy,'policy.csv')
save(pd.DataFrame(paths).fillna(0),'transitions.csv')
# H94 controls kept separately. Direction costs, not token changes.
c=pd.read_csv('controls.csv')
r=c.merge(t[['state','z','direction_context_pooled','earlier','answer_context_transfer','target']].rename(columns={'target':'picked_target'}),on='state',validate='1:1')
assert (r.uid.nunique()==26) and (r.target==r.picked_target).all()
save(r,'four_way.csv')
out=[]
for k,g in [('all',r),('strict',r[r.strict]),('strict_conflict',r[r.strict&r.conflict]),*list(r.groupby('mode')),*list(r.groupby('kind'))]:
 for key in ['z','earlier','direction_context_pooled','answer_context_transfer','target','always_B','always_A']:
  a=g.direction!=0
  pred=g[key]>0 if key in g else pd.Series(key=='always_B',index=g.index)
  out.append(dict(sample=k,rule=key,n=len(g),tasks=g.uid.nunique(),unequal=a.sum(),cost_hits=(pred[a]==(g.direction[a]>0)).sum(),
   natural_flip=(g.delta!=0).sum(),removed=((g.delta!=0)&(g.fixed_delta==0)).sum(),reversed=(g.delta*g.fixed_delta<0).sum(),
   maintained=(g.delta*g.fixed_delta>0).sum(),new=((g.delta==0)&(g.fixed_delta!=0)).sum()))
save(out,'interventions.csv')
save(m[['id','uid','mode','kind','bl','step','A','B','route','a_initial','a_written','b_initial','b_written','z','delta','pair_gain','answer_gain','third','strict','no_follow','bf_gain']],'decisions.csv')
print(pd.DataFrame(stats).query('sample=="main"').round(3).to_string(index=False))
print(holm(tests).query('sample=="main"').round(4).to_string(index=False))
side=[]
for k in ['main','strict','top2','Mixed','Pure','K','Q','Q_Pure','K_Pure','Q_Mixed','K_Mixed']:
 g=groups[k]
 for key,u in [('all',g),('adjacent',g[(g.A-g.B).abs()==1]),('apart',g[(g.A-g.B).abs()>1])]:
  for stage,val in [('write',u.target),('next',u.firstB-u.firstA)]:
   v=val*u.earlier
   side.append(dict(family='position',sample=k,span=key,stage=stage,n=len(u),tasks=u.uid.nunique(),earlier_only=(v>0).sum(),later_only=(v<0).sum(),
                  earlier_changed=((u.A<u.B)*(u.a_changed if stage=='write' else u.firstA)+(u.A>u.B)*(u.b_changed if stage=='write' else u.firstB)).sum(),
                  mean=v.mean(),**cluster(u,v)))
save(holm(side),'position.csv')
# Conditional on the original contrast actually changing correctness; selected controls only.
q=[]
for name,h in [('all',r),('strict',r[r.strict]),('strict_conflict',r[r.strict&r.conflict])]:
 for phase,n in [('all',h),('both_integer',h[(h.A_reason=='integer')&(h.B_reason=='integer')])]:
  v=n.delta.abs()-n.fixed_delta.abs()
  q.append(dict(family='control',sample=name,phase=phase,n=len(n),tasks=n.uid.nunique(),flips=n.delta.abs().sum(),fixed_flips=n.fixed_delta.abs().sum(),
             mean=v.mean(),**cluster(n,v)))
save(holm(q),'change_of_value.csv')

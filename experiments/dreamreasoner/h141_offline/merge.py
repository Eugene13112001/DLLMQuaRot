"""Track reconvergence in the partial block. All such indicators are post-action."""
from common import *
import gzip,orjson as js,hashlib
rng=np.random.default_rng(14105)
t=pd.read_csv('forks.csv.gz').set_index('id')
def snapshots(seq):
 d={};out={}
 for i,(h,t,p,c,w,q) in enumerate(seq,1):
  d.update(zip(c,w))
  out[len(d)]=(i,dict(d))
 return out
r=Path('../h137_offline')
path=r/'blocks.jsonl.gz'
assert hashlib.sha256(path.read_bytes()).hexdigest()==dict((s[66:],s[:64]) for s in (r/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines())[path.name]
out=[]
for i,x,y in map(js.loads,gzip.open(path)):
 a=snapshots(x);b=snapshots(y);n=max(a);assert n==max(b)
 both=sorted(set(a)&set(b))
 aligned=[k for k in both if set(a[k][1])==set(b[k][1])]
 joined=[k for k in aligned if a[k][1]==b[k][1]]
 j=min(joined,default=-1)
 m=next((k for k,(p,d) in a.items() if p==2));l=next(k for k,(p,d) in b.items() if p==2)
 r2='open'
 if m==l and m in aligned:r2='agreed' if m in joined else 'conflict'
 diffs=[u for u in a[n][1] if a[n][1][u]!=b[n][1][u]]
 assert bool(diffs)==bool(t.at[i,'local'])
 out.append(dict(id=i,after_two=r2,at_two_left=m,at_two_right=l,first_equal_size_and_mask=min(aligned),first_equal_state=j,partial_merge=int(0<j<n),changed_sites=' '.join(map(str,sorted(diffs))),final_diffs=len(diffs)))
d=t.join(pd.DataFrame(out).set_index('id'),validate='1:1').reset_index()
assert len(d)==len(out)
save(d[['id','uid','mode','source','kind','ref','pick','exact','extra','masks','after_two','at_two_left','at_two_right','first_equal_size_and_mask','first_equal_state','partial_merge','changed_sites','final_diffs','local','third','pair','delta']],'merge_events.csv.gz')
tests=[];units=[];counts=[]
def check(group,m,kind,g,flag,metric,name):
 x=g.assign(flag=flag.astype(int)).groupby(['uid','flag'])[metric].mean().unstack().reindex(columns=[0,1]).dropna()
 if len(x)==0:return
 attr=dict(family=group,mode=m,kind=kind,contrast=name,metric=metric)
 units.append(x.rename(columns={0:'low',1:'high'}).reset_index().assign(**attr))
 tests.append(dict(**attr,low=x[0].mean(),high=x[1].mean(),**mean_test(x[1]-x[0],rng)))
v=d[d.pick & (d.ref=='B')].copy()
v['route1']=np.select([v['first']==2,v['first']==1,v.shock==1],['two','one','peers'],'quiet')
v['nonterminal']=v[['at_two_left','at_two_right']].max(axis=1)<v.masks
for tag,z in [('leader',v),('strict',v[v.exact==1]),('isolated',v[(v.exact==1)&(v.extra==0)])]:
 for (m,k),g in z.groupby(['mode','kind']):
  for by in [['route1'],['after_two'],['after_two','nonterminal'],['route1','after_two'],['partial_merge']]:
   for vals,h in g.groupby(by):
    counts.append(dict(group=tag,mode=m,kind=k,by='+'.join(by),level='/'.join(map(str,vals)),n=len(h),tasks=h.uid.nunique(),changed=h.local.sum(),pair=h.pair.sum(),other=h.third.sum(),merged=h.partial_merge.sum(),graded=h.delta.count(),wins=(h.delta==1).sum(),losses=(h.delta==-1).sum()))
  q=g[g.nonterminal & (g.after_two!='conflict')]
  check(tag,m,k,q,q.after_two=='open','local','open_vs_agreed')
  q=g[(g.n_rest>0)&g.route1.isin(['quiet','two'])]
  check(tag,m,k,q,q.route1=='two','third','two_vs_quiet')
  q=g[(g.n_rest>0)&g.route1.isin(['one','two'])]
  check(tag,m,k,q,q.route1=='two','third','two_vs_one')
  q=g[(g.n_rest>0)&g.route1.isin(['peers','quiet'])]
  check(tag,m,k,q,q.route1=='peers','local','peers_vs_quiet')
a=pd.read_csv('native.csv.gz')
for m,g in a[(a.src=='H115') & (a.label>=2)].groupby('mode'):
 for y,h in g.groupby('label'):
  q=h[(h.b_wait>1)&(h.b_immediate==0)]
  check('still_masked',m,'Pure' if y==2 else 'Mixed',q,q.b_p1<q.b_p,'b_changed','postfall')
  x=h[h.b_rank==2].copy()
  x['low_p']=x.b_p<.4
  check('pre',m,'Pure' if y==2 else 'Mixed',x,x.low_p,'b_changed','below_.4')
save(counts,'merge_summary.csv');save(pd.concat(units),'merge_tasks.csv.gz')
test=holm(pd.DataFrame(tests));save(test,'merge_tests.csv')
print(test.query("family in ['still_masked','leader']").round(4).to_string(index=False))
print(v.groupby(['kind','nonterminal','after_two']).agg({'local':['size','sum'],'partial_merge':'sum','third':'sum'}))

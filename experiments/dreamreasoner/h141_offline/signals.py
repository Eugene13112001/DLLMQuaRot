"""Temporal diagnostics, pre-edit hidden scores and competing forecasts."""
from common import *
import hashlib
rng=np.random.default_rng(14104)
def load(h,name):
 d=D.parent/f'h{h}_offline'
 sha=dict((s[66:],s[:64]) for s in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines())
 assert hashlib.sha256((d/name).read_bytes()).hexdigest()==sha[name]
 return pd.read_csv(d/name,low_memory=False)
a=load(140,'timeline.csv.gz')
b=load(136,'single.csv.gz')
e=pd.read_csv('edits.csv.gz',low_memory=False)
t=a[a.H82swap==1].merge(e[e.src=='H82'],on=['key','n','mode','uid','block','step'],validate='1:1',suffixes=('_q',''))
assert len(t)==20634 and (t.category==t.kind).all() and (t.status=='ok').all()
t=t.merge(b[['key','n','a','a_wait','a_first','a_change']],on=['key','n'],validate='1:1')
assert len(t)==20634
for k,v in [('A','a'),('wait','a_wait'),('changed','a_change'),('first','a_first')]:
 print(k,(t[k]!=t[v]).sum())
 assert (t[k]==t[v]).all()
t['risk_low_p']=-t.pa
t['score_prior']=t.oldA.where(t.oldA>=0)
save(t,'hidden_link.csv.gz')
def auc(y,x):
 ok=np.isfinite(x);y=y[ok];x=x[ok]
 n=y.sum();m=len(y)-n
 if n and m:return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*m)
 return np.nan
rows=[]
for (m,k,u),g in t.groupby(['mode','kind','uid']):
 y=g.changed.to_numpy(bool)
 if y.all() or not y.any():continue
 for var,layers in [('value',L),('order',L),('both_dir',L),('gapscore',L),('same',['']),('score_prior',['']),('risk_low_p',[''])]:
  for layer in layers:
   x=g[var+str(layer)].to_numpy(float)
   rows.append(dict(mode=m,kind=k,uid=u,score=var,layer=layer or 0,n=len(g),auc=auc(y,x)))
r=pd.DataFrame(rows);save(r,'hidden_tasks.csv.gz')
tests=[]
for (m,k,x,l),g in r.groupby(['mode','kind','score','layer']):
 tests.append(dict(mode=m,kind=k,score=x,layer=l,family='hidden',auc=g.auc.mean(),**mean_test(g.auc.dropna()-.5,rng)))
res=holm(pd.DataFrame(tests));save(res,'hidden_tests.csv')
print(res.query("layer==35 or layer==0").round(4).to_string(index=False))
# Does the next-step forecast survive? Direct within-task comparison of third sites after the two orders.
f=pd.read_csv('forks.csv.gz')
f=f[f.pick & (f.ref=='B')].copy()
f['other_diff']=f.third_n>0
f['erasures']=(f.a_changed+f.b_changed)
f['route1']=np.select([f['first']==2,f['first']==1,f.shock==1],['two','one','peers'],'quiet')
f['offset']=f.pair_change>0
out=[];tests=[];unit=[]
for group,sub in [('leader',f),('strict',f[f.exact==1]),('isolated',f[(f.exact==1)&(f.extra==0)])]:
 for (m,kind),g in sub.groupby(['mode','kind']):
  for by in ['type','same','route1']:
   for v,x in g.groupby(by):
    out.append(dict(group=group,mode=m,kind=kind,by=by,level=v,n=len(x),tasks=x.uid.nunique(),both_flip=(x.pair_change==2).sum(),one_flip=(x.pair_change==1).sum(),pair_same=(x.pair_change==0).sum(),third=x.third.sum(),same_block=(x.local==0).sum(),graded=x.delta.count(),wins=(x.delta==1).sum(),losses=(x.delta==-1).sum()))
 for m,g in sub.groupby('mode'):
  for tag,flag,mask in [('same',g.same,g.kind=='Pure'),('A_only',g.type=='A_only',g.type.isin(['neither','A_only'])),('B_only',g.type=='B_only',g.type.isin(['neither','B_only']))]:
   for target in ['a_changed','b_changed','pair_change','local']:
    d=g.assign(flag=flag.astype(int))[mask].groupby(['uid','flag'])[target].mean().unstack().reindex(columns=[0,1]).dropna()
    if not len(d):continue
    unit.append(d.rename(columns={0:'low',1:'high'}).reset_index().assign(group=group,mode=m,flag=tag,target=target))
    tests.append(dict(family=group+'_position',mode=m,flag=tag,target=target,low=d[0].mean(),high=d[1].mean(),**mean_test(d[1]-d[0],rng)))
save(out,'competition.csv');save(pd.concat(unit),'competition_tasks.csv.gz');save(holm(pd.DataFrame(tests)),'competition_tests.csv')

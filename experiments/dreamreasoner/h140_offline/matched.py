"""Fixed BF pair. Direct cross-quantizer distortion available on common contexts only."""
from local import *
from scipy.stats import spearmanr
rng=np.random.default_rng(14002)
a=pd.read_csv('matched.csv')
assert not a.duplicated(['uid','ctx']).any()
print(a.groupby(['src','gate','sameBF','available']).size())
assert (a.groupby('src').size().loc[['H64','H82']].to_numpy()==[10,102]).all()
a=a[(a.gate==1)&(a.sameBF==1)&(a.available==1)].copy()
rows=[];units=[]
for src,g in a.groupby('src'):
 for sl,b in [('all',g),('no_ties',g[g.tie==0]),('leader_flip',g[g['diff']==1]),('same_leader',g[g['diff']==0]),
              ('Pure_only',g[((g.Qkind=='Pure')|(g.Kkind=='Pure'))&(g.Qkind!='Mixed')&(g.Kkind!='Mixed')]),
              ('any_Mixed',g[(g.Qkind=='Mixed')|(g.Kkind=='Mixed')])]:
  if not len(b):continue
  for l in L:
   sz=b[f'size{l}']
   for method in ['proj','errproj']:
    q=b[f'{method}{l}']
    keep=(b['shift']!=0)&(q!=0)
    d=np.sign(q[keep])*np.sign(b['shift'][keep])*.5
    tm=d.groupby(b.uid[keep]).mean()
    for uid,u in tm.items():
     units.append(dict(src=src,slice=sl,layer=l,method=method,uid=uid,agreement=u+.5))
    rec=dict(family=src+'_'+sl,src=src,slice=sl,layer=l,method=method,n=len(b),n_signed=len(d),total_tasks=b.uid.nunique(),
      correct=(d>0).sum(),accuracy=tm.mean()+.5)
    if len(b)>=4 and b['shift'].nunique()>1:
     rec.update(rho=spearmanr(q,b['shift']).statistic,rho_norm_size=spearmanr(sz,b['shift'].abs()).statistic,
          rho_proj_size=spearmanr(q.abs(),b['shift'].abs()).statistic)
    rec.update(mean_test(tm,rng))
    rows.append(rec)
t=holm(pd.DataFrame(rows))
save(t,'matched_tests.csv');save(units,'matched_tasks.csv')
print(t.query("slice=='all'").round(4).to_string(index=False))

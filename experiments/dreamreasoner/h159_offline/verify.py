from fit import *
if '--archive' in sys.argv:
 for s in Path('SHA256.txt').read_text(encoding='utf8').splitlines():assert sha(Path(s[66:]).read_bytes())==s[:64],s[66:]
else:
 for fn in ['sources.json','baseline_sources.json','support_sources.json']:
  for k,h in js.loads(Path(fn).read_bytes()).items():
   i,name=k.split('/',1);assert sha(src(int(i),name).read_bytes())==h
v=get('inventory.csv')
assert len(v)==572 and v.captures.sum()==82455
mem=np.load('memory.npz');d,t=load('obs')
assert len(d)==81803 and (d.kind=='Mixed').sum()==5249
a=get('retrieval.csv.gz').join(get('baselines.csv.gz').set_index('idx'),how='inner')
a=a[a.matched35==0]
assert len(a)==69107 and (a.ref35==a.at1).sum()==2036 and (a.ref35==a.final).sum()==2177
b=a[a.near35>.95]
assert len(b)==1611 and b.early.sum()==519 and (b.ref35==b.at1).sum()==204
for key,g in d.groupby('key'):
 y=mem[key]
 assert np.array_equal(t.prior[g.index],np.searchsorted(y[:,0],g.bl))
 j=g.index.to_numpy()
 ix=t.loc[j,[s+'_index'+str(l) for s in 'LR' for l in layers]].to_numpy()
 s0,k0=np.nonzero(np.isfinite(ix));k=ix[s0,k0].astype(int)
 assert np.all(k<t.prior.values[j[s0]]) and np.all(k>=0)
 assert np.array_equal(y[k,4],t.loc[j,[s+'_id'+str(l) for s in 'LR' for l in layers]].to_numpy()[s0,k0])
 assert np.all(y[k,2]<d.n.values[j[s0]]) and np.all(y[k,0]<d.bl.values[j[s0]])
print('All previous references checked',flush=True)
report=get('scores.csv')
for which in ['pair','full','obs']:
 d,t=load(which);obs=which=='obs'
 assert len(d)=={'obs':81803,'pair':718,'full':841}[which]
 if which=='pair':
  assert d.mutual.sum()==190 and d.grade.sum()==30 and d.grade.count()==128
  assert len(get('examples.csv.gz'))==8*(t.prior>0).sum()
 p=get('pred_'+which+'.csv.gz');cfg=get('fits_'+which+'.csv');weights=np.load('weights_'+which+'.npz')
 fx=make(d,t,obs);ref=None
 if which=='pair':
  ref=dict(np.load('baseline.npz'))
  ref['P']=d[['ptL','ptR','gap','mean','p3']].values
 count=0
 for label in (['early'] if obs else ['mutual','grade'] if which=='pair' else ['mutual']):
  for r,q,f,i,j in splits(d,label):
   c=cfg[(cfg.route==r)&(cfg.target==q)&(cfg.fold==f)&cfg.labels.str.startswith(label)].set_index('model')
   mask=(p.route==r)&(p.target==q)
   if f!=-1:mask&=p.fold==f
   frames=[]
   for name in (['early','changed'] if obs else [label]):
    b=p[mask&(p.label==name)];frames.append(b)
    assert np.array_equal(b.row,j) and np.array_equal(b.y,d[name].values[j])
    assert not set(b.uid)&set(d.uid.iloc[i])
   for name,x in design(fx,i,ref):
    row=c.loc[name];count+=1
    assert row['hash']==sha(i.astype('<i8').tobytes())
    pred=x[j]@weights[row.fit]
    for k,b in enumerate(frames):assert np.allclose(pred[:,k],b[name],atol=1e-8)
 assert count==len(cfg)
 for (label,r),g in p.groupby(['label','route']):
  z=report[(report['sample']==which)&(report.label==label)&(report.route==r)&(report.subset=='all')&(report.kind=='all')]
  for rec in z.itertuples():
   a=g.sort_values(rec.model)
   u=a.groupby(rec.model).y.agg(['sum','size'])
   neg=u['size']-u['sum'];pos=u['sum']
   v=(pos@(neg.cumsum()-neg/2))/(pos.sum()*neg.sum())
   assert np.isclose(v,rec.auc)
 print(which,len(p),'predictions,',count,'fits OK',flush=True)

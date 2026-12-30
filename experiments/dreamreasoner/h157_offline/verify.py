from fit import *
from scipy.stats import rankdata
if '--archive' in sys.argv:
 for line in Path('SHA256.txt').read_text(encoding='utf-8').splitlines():assert sha(Path(line[66:]).read_bytes())==line[:64]
else:
 for s,h in json.loads(Path('sources.json').read_text()).items():
  num,k=s.split('/',1);assert sha(src(int(num),k).read_bytes())==h
d,b,g,grams,y=data();n=len(d)
assert n==718 and d.uid.nunique()==259 and d.kind.value_counts().to_dict()=={'Pure':643,'Mixed':75}
assert d.state.is_unique and d.native.all() and d['ref'].eq('B').all()
assert d.clean_gain.count()==521 and d.strict_gain.count()==242
assert ((d.clean_gain==np.where(d.L==d.A,d.goldA-d.goldB,d.goldB-d.goldA))|d.clean_gain.isna()).all()
byid=d.set_index('id');seen=set()
for k,x,z,blocks in lines('audit.jsonl.gz'):
 assert k not in seen;seen.add(k);r=byid.loc[k]
 assert x[0][:3]==z[0][:3] and x[0][3]==[r.A] and z[0][3]==[r.B]
 assert sha(js.dumps([r.uid,r['mode'],int(r.bl),int(r.A),int(r.B),x[0][:3]]))==r.state
 for arm in [x,z]:
  h,t,p,c,wr,_=arm[0];j=r.L if c[0]==r.R else r.R;s='L' if j==r.L else 'R'
  hh,tt,pp=arm[1][:3]
  assert t[h.index(j)]==r['tok'+s] and tt[hh.index(j)]==r[s+'next_id']
  assert (tt[hh.index(j)]!=t[h.index(j)])==r[s+'early']
  assert np.isclose(pp[hh.index(j)]-p[h.index(j)],r[s+'dp'])
  final=blocks[0][2 if j==r.L else 1]
  assert final[j]==r[s+'after'] and (final[j]!=t[h.index(j)])==r[s+'flip']
 for off,f,h in blocks:
  if f is None or h is None or (off and min(f+h)<0):assert pd.isna(r['dist'+str(off)])
  else:assert sum(a!=b for a,b in zip(f,h))==r['dist'+str(off)]
assert len(seen)==718
assert set(get('review.csv').id)==set(d[d.dir1!=0].id) and d.dir1.abs().sum()==60
assert ((d.change==2)&(d.div1==1)).sum()==187
cfg=get('fits.csv');p=get('predictions.csv.gz')
assert len(cfg)==189 and len(p)==718*36
w=np.load('weights.npz')
for route,fold,train,test in splits(d):
 assert not set(d.uid[train])&set(d.uid[test])
 i=np.flatnonzero(np.tile(train,2));j=np.flatnonzero(test)
 mats=mk(b,g,grams,i)
 for r in cfg[(cfg.route==route)&(cfg.fold==fold)].itertuples():
  assert np.array_equal(w[r.key+'_train'],i)
  z=p[p.fit==r.key]
  assert np.array_equal(d.id.values[j],z.id)
  x=mats[r.model]
  for t,s in enumerate('LR'):
   pred=(x[j+n*t]+1)@w[r.key]
   assert np.allclose(pred,z[[s+'early',s+'write',s+'dp']],atol=1e-8)
print('Verified 718 input pairs, 189 fits, 25848 pair predictions',flush=True)
met=get('metrics.csv')
for route,sample in [('quant',p[p.route.str.startswith('quant_')]),('domain_LCB',p[p.route=='domain_LCB']),('domain_Math',p[p.route=='domain_Math'])]:
 for model,a in sample.groupby('model'):
  t=byid.loc[a.id]
  for group in ['all','Pure','Mixed']:
   m=t.kind.eq(group).to_numpy() if group!='all' else np.ones(len(a),bool)
   lab=t[['Learly','Rearly']].values[m].ravel()
   v=a[['Learly','Rearly']].values[m].ravel()
   delta=v[lab==1,None]-v[lab==0]
   observed=((delta>0)+.5*(delta==0)).mean()
   row=met[(met.route==route)&(met.group==group)&(met.model==model)&(met.label=='early')&(met.test=='risk')]
   assert len(row)==1 and np.isclose(observed,row.auc.iloc[0])
assert len(get('contrasts.csv')) and len(get('pair_scores.csv'))
print('Verified 81 transfer ROC AUCs and both trajectories at all saved offsets')

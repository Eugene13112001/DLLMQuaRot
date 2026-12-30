from models import *
if '--archive' in sys.argv:
 for s in Path('SHA256.txt').read_text(encoding='utf8').splitlines():assert sha(Path(s[66:]).read_bytes())==s[:64]
else:
 for f in ['sources.json','history_sources.json','fit_sources.json']:
  for k,h in js.loads(Path(f).read_bytes()).items():
   i,name=k.split('/',1);assert sha(src(int(i),name).read_bytes())==h
d,k,fe=data()
s=get('cases.csv.gz')
assert len(d)==718 and d.uid.nunique()==259 and d.state.is_unique
assert set(d[d.mutual==1].id)==set(s.id) and len(s)==190
assert s.same_prefix.all() and s.trace_pair.nunique()==190
assert s.outcome.value_counts().to_dict()=={'fix':13,'loss':17,'pass':47,'fail':51,'review':1,'unknown':61}
seq={h:t for h,t,_ in lines('sequences.jsonl.gz')}
assert len(seq)==358
for r in s.itertuples():
 a,b=seq[r.shaA],seq[r.shaB]
 assert len(a)==r.Alength and len(b)==r.Blength
 assert a[:r.bl]==b[:r.bl] and a[r.first_diff]!=b[r.first_diff]
 assert a[r.bl+r.A]==r.a_initial and b[r.bl+r.B]==r.b_initial
 assert a[r.bl+r.B]==r.b_written!=r.b_initial and b[r.bl+r.A]==r.a_written!=r.a_initial
 if r.outcome in ('fix','loss','pass','fail'):
  assert r.outcome=={(0,1):'fix',(1,0):'loss',(1,1):'pass',(0,0):'fail'}[r.goldA,r.goldB]
assert set(get('review30.csv').id)==set(s[s.answer_diff==1].id)
assert set(get('details.csv.gz').id)==set(s.id)
assert s[s.answer_diff==1].n_period.sum()==7 and s[s.answer_diff==1].n_cap.sum()==12
h=get('history.csv')
for w,n in [('last',369),('four',531),('all',565)]:
 assert d[w].sum()==n and (h[w+'_last_n']<h.n).all()
assert h.block.eq(d.bl).all()
print('Verified 718 states, 190 paired continuations, 128 scores and 30 reviews',flush=True)
pred=get('predictions.csv.gz');cfg=get('fits.csv');weights=np.load('weights.npz')
assert len(pred)==2410 and len(cfg)==448
for label,route,t,f,tr,te in splits(d):
 i,j=map(np.flatnonzero,(tr,te))
 assert not set(d.uid[tr])&set(d.uid[te])
 pm=pred[(pred.route==route)&(pred.target==t)&(pred.label==label)]
 if route!='domain':pm=pm[pm.fold==f]
 assert pm.id.to_list()==d.id[te].tolist() and np.array_equal(pm.y,d.loc[te,label])
 m=matrices(i,k,fe)
 c=cfg[(cfg.route==route)&(cfg.target==t)&(cfg.label==label)&(cfg.fold==f)]
 assert len(c)==14
 for r in c.itertuples():
  assert np.array_equal(weights[r.fit+'_ids'],i)
  assert np.allclose((m[r.model][j]+1)@weights[r.fit],pm[r.model],atol=1e-8)
a=get('scores.csv');count=0
for r in a[a.subset=='all'].itertuples():
 g=pred[(pred.label==r.label)&(pred.route==r.route)]
 v=g[r.model].values;y=g.y.values==1
 diff=v[y,None]-v[~y]
 assert np.isclose(((diff>0)+0.5*(diff==0)).mean(),r.auc)
 count+=1
assert count==75
print('Verified 448 fits, 2410 held-out rows and 75 AUCs')

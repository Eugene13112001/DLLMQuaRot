from prepare import *
import sys
if '--archive' in sys.argv:
 for ln in Path('SHA256.txt').read_text().splitlines():
  assert hashlib.sha256(Path(ln[66:]).read_bytes()).hexdigest()==ln[:64]
s=pd.read_csv('states.csv.gz')
f=pd.read_csv('features.csv.gz')
p=pd.read_csv('predictions.csv.gz')
j=pd.read_csv('all.csv.gz')
assert len(j)==3670 and len(s)==s.state.nunique()==1944 and s.state.equals(p.state)
assert s.idx.tolist()==list(range(len(s)))
assert s.groupby('uid')[['14201','14202','14203']].nunique().max().max()==1
w=np.load('models.npz',allow_pickle=False)
kernel=np.load('kernel.npy',allow_pickle=False)
fits=pd.read_csv('fits.csv')
assert len(fits)==fits.key.nunique()==540
checks={}
for r in fits.itertuples():
 k=r.key
 i,j=w[k+'_i'],w[k+'_j']
 assert len(i)==r.train and len(j)==r.test
 assert set(s.uid.iloc[i]).isdisjoint(s.uid.iloc[j])
 assert (s['mode'].iloc[j]==r.mode).all() and s.conflict.iloc[i].all()
 assert (s[str(r.seed)].iloc[j]==r.fold).all()
 if r.route=='transfer':assert (s['mode'].iloc[i]!=r.mode).all()
 if r.method=='hidden':
  est=kernel[np.ix_(s.slot.values[j],s.slot.values[i])]@w[k+'_dual']
 else:
  a,b,c=w[k+'_linear']
  est=np.clip((f.to_numpy()[j,:len(a)]-a)/b,-5,5)@c+w[k+'_bias']
 field=k.rsplit('_',2)[0]
 assert np.allclose(p[field].to_numpy()[j],est,atol=1e-8)
 checks.setdefault(field,np.zeros(len(s),int))[j]+=1
for col,v in checks.items():
 assert np.array_equal(v,p[col].notna().astype(int))
 base=col.rsplit('_',1)[0]
 assert np.allclose(p[base],p[[base+'_'+str(k) for k in (14201,14202,14203)]].mean(axis=1),equal_nan=True)
d=pd.read_csv('decisions.csv')
assert len(d)==1622 and d.uid.nunique()==307
assert (d.z>0).sum()==784 and (d.delta.notna()).sum()==1228
xa=(d.a_initial!=d.a_written).astype(int);xb=(d.b_initial!=d.b_written).astype(int)
assert ((xa+xb)==1).sum()==136 and ((xa+xb)==2).sum()==371
assert ((xb-xa)*d.z>0).sum()==84 and ((xb-xa)*(d.A-d.B)>0).sum()==85
assert np.where(d.z>0,xa,xb).sum()==423 and xb.sum()==436
assert ((d.z>0)&(d.delta==1)).sum()==58 and ((d.z>0)&(d.delta==-1)).sum()==40
assert d[d.strict].answer_gain.sum()==-3 and d[d.strict].delta.count()==286
g=pd.read_csv('four_way.csv')
assert len(g)==37 and g.uid.nunique()==26
h=g[g.strict&g.conflict]
assert len(h)==15 and h.no_follow.all() and h.delta.abs().sum()==11 and h.fixed_delta.abs().sum()==2
assert (g.delta-g.fixed_delta==g.cost_b-g.cost_a).all()
v=g.set_index('id').loc[3307]
assert v.a_written==v.bf_a and v.b_written==v.bf_b and (v.A_pred,v.B_pred,v.C_pred)==(896,996,896)
u=pd.read_csv('control_check.csv')
assert len(u)==74 and u.changes.sum()==58 and not (u.effect[u.changes==0]!=0).any()
result=dict(models=len(fits),replayed=int(sum(x.sum() for x in checks.values())),unique=len(s),primary=len(d),tasks=d.uid.nunique(),controls=len(g),status='OK')
if '--archive' not in sys.argv:Path('validation.json').write_text(json.dumps(result,indent=2))
print(result)

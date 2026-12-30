"""Independent readback: unit counts, matching, rank metrics, inputs and fitted parameters."""
from local import *
from scipy.stats import mannwhitneyu
import hashlib,sys,scipy,orjson,platform,json
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
a=load()
iv=pd.read_csv('inventory.csv')
assert not a.duplicated(['key','n']).any() and len(iv)==572 and len(a)==82455
assert iv.bytes.sum()==36413112320 and iv.gates.sum()==a.gate.sum()==78365
assert np.array_equal(a.groupby('key').size().reindex(iv.key,fill_value=0),iv.captures)
expected={('H64','Q'):(4926,1778,486),('H64','K'):(4814,1605,126),('H82','Q'):(37162,13333,3754),('H82','K'):(31463,10615,850)}
for k,b in a[a.gate==1].groupby(['src','mode']):
 assert (len(b),(b.kind=='Pure').sum(),(b.kind=='Mixed').sum())==expected[k]
assert np.allclose(a.gap,a.p-a.p2) and np.allclose(a.err,a.gap-a.bfgap)
assert ((a.kind=='Same')==(a.qa==a.bfpos)).all()
assert a.groupby('uid').fold.nunique().max()==1 and (a.fold.eq(-1)==a.src.eq('H82')).all()
assert (a.loc[a.prefix,'signature']).all()
assert a.loc[a.edit,'key'].is_unique
assert not a.loc[a.prefix & (a.h_swap.eq(1)|a.H82swap.eq(1)),'key'].duplicated().any()
path=a[a.src=='H82'].copy()
assert not (path.prefix & ((~path.prefix | path.h_swap.eq(1) | path.H82swap.eq(1)).groupby(path.key).cumsum().groupby(path.key).shift(fill_value=0)>0)).any()
models=np.load('axes.npz',allow_pickle=False)
assert len(models.files)==288
for name,x in models.items():
 if name.endswith('_beta'):assert x.shape==(4096,2)
 assert np.isfinite(x).all()
for r in pd.read_csv('directions.csv').itertuples():
 b=a[(a.src=='H64')&(a.gate==1)&(a.fold!=r.fold)]
 if r.mode!='both':b=b[b['mode']==r.mode]
 assert len(b)==r.n and b.uid.nunique()==r.tasks
 assert np.isclose(b.gap.mean(),models[f'{r.fold}_{r.mode}_{r.layer}_gap'])
t=pd.read_csv('layer_tests.csv');u=pd.read_csv('task_metrics.csv.gz')
assert not u.duplicated(['uid','mode','layer','kind','slice','scheme']).any()
for r in t.itertuples():
 b=u[(u.src==r.src)&(u['mode']==r.mode)&(u.kind==r.kind)&(u['slice']==r.slice)&(u.scheme==r.scheme)&(u.layer==r.layer)]
 assert len(b)==r.tasks and np.isclose((b.full-b.base).mean(),r.mean,atol=2e-9)
n=0
for r in u[u['slice']=='main'].sample(n=96,random_state=140).itertuples():
 b=a[(a.uid==r.uid)&(a['mode']==r.mode)&(a.gate==1)]
 m={'pooled':'both','within':r.mode,'transfer':'K' if r.mode=='Q' else 'Q'}[r.scheme]
 s=b[f'{m}_base{r.layer}']+b[f'{m}_dir{r.layer}']-b.gap
 y=b.kind.ne('Same') if r.kind=='all' else b.kind.eq(r.kind)
 y0=b.kind.eq('Same')
 assert y.sum()==r.pos and y0.sum()==r.neg
 assert np.isclose(mannwhitneyu(s[y],s[y0]).statistic/(r.pos*r.neg),r.full,atol=2e-9)
 n+=1
a1=pd.read_csv('matched.csv')
assert len(a1)==112 and a1.uid.nunique()==63
assert np.allclose(a1['shift'],a1.Qgap-a1.Kgap)
for m in ['Q','K']:
 d=a1.merge(a[a['mode']==m],on=['uid','ctx'],validate='1:1')
 assert len(d)==len(a1) and (d['n']==d[m+'n']).all() and (d.kind==d[m+'kind']).all()
f=Path('../h95_offline/exact.csv.gz')
if f.exists():
 assert sha(f)=='4fcde05ce538dfc5ecc359985428bb5cd5b4a39ff9bb1194eb7d2600b72656f7'
 orig=pd.read_csv(f)
 assert set(zip(orig.uid,orig.ctx))==set(zip(a1.uid,a1.ctx))
s=pd.read_csv('h17_tests.csv')
z=pd.read_csv('h17_tasks.csv.gz')
assert not z.duplicated(['uid','mode','scope','kind']).any()
for r in s.sample(n=80,random_state=140).itertuples():
 b=z[(z['mode']==r.mode)&(z.kind==r.kind)&(z.scope==r.scope)&z.clean.eq(True)]
 if r.grade=='strict':b=b[b.strict_grade.eq(True)]
 x=b.loc[b.result==r.positive,r.metric+str(r.layer)].to_numpy()
 y=b.loc[b.result==r.negative,r.metric+str(r.layer)].to_numpy()
 assert (len(x),len(y))==(r.n_pos,r.n_neg)
 assert np.isclose(((x[:,None]>y)+.5*(x[:,None]==y)).mean(),r.auc)
for p in ['layer_tests','matched_tests','direction_tests','h17_tests','h17_opposite']:
 d=pd.read_csv(p+'.csv')
 assert ((d.holm.fillna(1)>=d.p.fillna(1)-1e-8)&(d.holm.fillna(1)<=1)).all()
out=dict(verified=True,traces=len(iv),bytes=int(iv.bytes.sum()),captures=len(a),gate=int(a.gate.sum()),task_auc_checked=n,
 h17_auc_checked=80,matched_states=len(a1),matched_H95=f.exists(),python=sys.version,system=platform.platform(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,orjson=orjson.__version__)
Path('validation.json').write_text(json.dumps(out,indent=2))
print(out)

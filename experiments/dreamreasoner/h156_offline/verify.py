from common import *
from scipy.special import expit
from scipy.stats import rankdata
if '--archive' in sys.argv:
 for s in Path('SHA256.txt').read_text(encoding='utf-8').splitlines():assert sha(Path(s[66:]).read_bytes())==s[:64]
else:
 for s,h in json.loads(Path('sources.json').read_text())['refs'].items():
  i,k=s.split('/',1)
  assert sha(src(int(i),k).read_bytes())==h
d=get('states.csv')
assert len(d)==366 and d.identity.nunique()==335 and d.history_job.nunique()==361
assert d.representative.sum()==335 and not d.both.any()
assert len(get('exact_hits.csv'))==0 and get('checked_files.csv').captures.sum()==9797
a=get('earlier_hits.csv')
assert len(a)==7 and (a.L&a.R).sum()==3
z=np.load('earlier_only.npz')
assert len(z.files)==9 and all(z[k].shape==(4,4096) for k in z)
for i,r in enumerate(lines('inputs.jsonl.gz')):
 x=d.loc[i];assert i==r['row'] and x.identity==r['identity']
 assert sha(js.dumps(r['prompt_ids']))==x.prompt_id_sha and sha(js.dumps(r['history']))==x.history_sha
 assert (len(r['prompt_ids'])+x.block)%32==0 and len(r['history'])+1==x.n
 vals={}
 for b,step,c,w in r['history']:
  for j,v in zip(c,w):
   assert b+j not in vals
   vals[b+j]=v
 prefix=[vals[j] for j in range(x.block)]
 block=[vals.get(x.block+j,151669) for j in range(32)]
 assert prefix==r['prefix'] and block==r['masked']
 assert [j for j,t in enumerate(block) if t==151669]==r['hidden']
 assert sha(js.dumps([x.prompt_id_sha,int(x.block),prefix,block]))==x.identity
 assert sha(js.dumps([r['hidden'],r['tokens'],r['probs']]))==x.pair_probability_sha
assert i==365
p=get('predictions.csv.gz')
w=dict(np.load('baseline_weights.npz'))
f=get('features.csv')
sets=json.loads(Path('features.json').read_text())
cfg=get('folds.csv.gz')
for r in cfg.itertuples():
 train=d.iloc[list(map(int,r.rows.split()))]
 assert train.uid.ne(r.heldout).all() and train['mode'].eq(r.source).all()
 assert (r.source==r.target)==(r.route=='within')
 test=p[(p.uid==r.heldout)&(p.label==r.label)&(p.route==r.route)&(p['mode']==r.target)]
 assert len(test)>0 and test.representative.all()
 X=f.loc[test.row,sets[r.model]].to_numpy()
 b=w[r.fit+'_beta'];z=(X-w[r.fit+'_mean'])/w[r.fit+'_sd']
 assert np.allclose(expit(np.clip(z,-6,6)@b[:-1]+b[-1]),test[r.model],atol=1e-8)
assert len(cfg)==552
for r in get('metrics.csv').itertuples():
 t=p[(p.label==r.label)&(p.route==r.route)&(p['mode']==r.target)]
 y=t[r.label].to_numpy(bool);score=t[r.model].to_numpy()
 diff=score[y,None]-score[None,~y]
 assert np.isclose(((diff>0)+0.5*(diff==0)).mean(),r.auc)
s=get('consistency.csv')
t=d[d.representative & d.flip_if_L.notna()]
assert len(t)==238 and s.inconsistent[t.index].sum()==102 and t.flip_if_L.sum()==103
assert (s.inconsistent[t.index]*t.flip_if_L).sum()==100
print('OK 366 pre-decision inputs reconstructed, 335 distinct, 361 histories, 552 control fits and 32 AUCs reproduced.')

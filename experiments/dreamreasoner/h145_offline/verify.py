from common import *
from ridge import fold
import sys
a=panel()
x=a[a.eligible];y=a[a.raw_ok]
assert len(a)==1714 and a.uid.nunique()==857 and x.uid.nunique()==747
assert a.clean.sum()==1650 and len(x)==1346 and len(y)==1000 and y.uid.nunique()==657
assert x.delta.ne(0).sum()==176 and x.loc[x.delta!=0].uid.nunique()==149
assert (a[a.clean & ~a.eligible].delta==0).all()
assert x.avg35.notna().sum()==382 and x.drift35.notna().sum()==240
b=pd.read_csv('blocks.csv.gz').merge(x[['key','block','pass_id','step']],on='key',suffixes=['','_target'],validate='m:1')
assert (b.block<b.block_target).all()
bb=b.groupby('key').sum(numeric_only=True)
c=y.set_index('key').loc[bb.index]
assert (bb.tokens==c.block).all() and (bb.passes==c.pass_id-c.step).all()
assert np.allclose(c.revision,bb.changes/bb.exposures.clip(lower=1)) and np.allclose(c.unc,bb.unc_sum/bb.passes)
v=pd.read_csv('hidden_prefix.csv.gz')
assert (v.n<=v.stop).all() and ((v.n==v.stop)==v.edit).all()
r=pd.read_csv('sources_audit.csv.gz')
assert r.source_key.is_unique and r[r.status=='ok'].groupby('key').signature.nunique().max()==1
w=pd.read_csv('windows.csv.gz')
assert w.groupby('key').size().eq(4).all()
assert w.loc[w.window.eq(64),'blocks'].max()<64
s=subsets(a);rechecked=0
for diag in (False,True):
 pre='diagnostic_' if diag else ''
 m=pd.read_csv(pre+'models.csv.gz',dtype={'fold':str})
 p=pd.read_csv(pre+'predictions.csv.gz',dtype={'fold':str})
 keys=['scope','mode','target' if diag else 'route']
 assert not p.duplicated(keys+['key']).any()
 for (scope,mode,kind),z in p.groupby(keys):
    d=s[scope].sort_values(['uid','mode'])
    route='cross' if diag else kind
    assert set(d[d['mode']==mode].key)==set(z.key)
    ms=m[(m.scope==scope)&(m['mode']==mode)&(m[keys[-1]]==kind)]
    splits=d.bench if route=='both' else d.uid.map(fold).astype(str)
    for (model,f),part in ms.groupby(['model','fold']):
        assert len(part)==1
        row=part.iloc[0]
        train=d[(splits!=f)&(d['mode'].eq(mode) if route=='within' else d['mode'].ne(mode))]
        test=d[(splits==f)&d['mode'].eq(mode)]
        assert not set(train.uid)&set(test.uid)
        if not diag:assert hashlib.sha256('\n'.join(train.key).encode()).hexdigest()==row.train_sha
        coef=row.dropna().loc['intercept':].astype(float)
        assert not set(coef.index)&{'h17','native','bf_len','result','bf_proxy','swaps','delta','uid','mode','kind'}
        pred=coef.iloc[0]+test[coef.index[1:]].to_numpy()@coef.iloc[1:].to_numpy()
        assert np.allclose(pred,z.set_index('key').loc[test.key,model],atol=1e-7)
        rechecked+=len(test)
checks={k:pd.read_csv(k+'.csv').holm.min() for k in ['associations','transfer_tests','paired']}
assert min(checks.values())>.05
t=pd.read_csv('timing.csv')
assert t['first'].sum()==1346 and t.loc[t.period=='0-1k','first'].sum()==1341
report=dict(tasks=int(a.uid.nunique()),sources=len(r),usable=len(x),full=len(y),scores_checked=int(rechecked),
   hidden_history=int(x.avg35.notna().sum()),versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,python=sys.version),min_holm={k:float(v) for k,v in checks.items()})
print(json.dumps(report,indent=2))
if '--archive' in sys.argv:
 for line in Path('SHA256.txt').read_text().splitlines():
    h,f=line.split('  ',1);assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
 print('Manifest OK')
else:Path('validation.json').write_text(json.dumps(report,indent=2)+'\n')

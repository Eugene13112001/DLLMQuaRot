"""Validate outputs against the published H180 decision table and raw H168 patches."""
import pandas as pd
import numpy as np
from prepare import sha,O,H,D,read173
import json,zipfile,orjson
if not __debug__:raise RuntimeError('Assertions required')
def table(n):return pd.read_csv(O/(n+'.csv.gz'),dtype={'case':str})
a=table('inputs180')
d=pd.read_csv(O.parent/'h180_results/decisions.csv.gz')
assert len(d)==31806 and not d.duplicated(['job','mode','arm']).any()
# Descriptive control using the remaining ZZ_YY arm. Recombine the effect
# of the old prefix with recent pre-rounding history at the same BF anchor.
hist=[]
for mode in ['Q','K']:
    sub=d[d['mode']==mode]
    for metric in ['pos_margin','token_margin']:
        wide=sub.pivot(index='job',columns='arm',values=metric)
        bf=d[d.arm=='BF'].set_index('job')[metric].reindex(wide.index)
        old=wide.old_only-bf
        recent=wide.history_only-bf
        actual=wide.restore_both-bf
        uid=sub[sub.arm=='native'].set_index('job').uid.reindex(wide.index)
        assert len(wide)==1674 and not wide.isna().any().any()
        hist.append(pd.DataFrame(dict(mode=mode,metric=metric,uid=uid,old=old,history=recent,
            actual=actual,interaction=actual-old-recent)).reset_index())
save_history=pd.concat(hist,ignore_index=True)
assert len(save_history)==6696
save_history.to_csv(O/'history_control.csv.gz',index=False,compression={'method':'gzip','mtime':0})
for case,arm in [('A','native'),('B','restore_both'),('age','native')]:
    b=a[a['case']==case].merge(d[d.arm==arm],on=['uid','mode','job','fold'],validate='1:1',suffixes=['','_old'])
    assert len(b)==3348 and (b.fp==b.observed).all() and (b.native==b.native_old).all()
    assert np.allclose(b.pos_margin,b.P_target) and np.allclose(b.token_margin,b.T_target)
    for k in ['target','base','k','v']:
        assert np.allclose(b['P_'+k],b['Y_'+k]+np.maximum(0,-b['T_'+k]))
    assert (b.groupby('state')['mode'].nunique()==2).all()
z=zipfile.ZipFile(O.parent/'h168_diagnostics/H168_diagnostics88.zip')
p=table('all168_layers')
assert len(p)==6336
for k,g in p.groupby('id'):
    raw=orjson.loads(z.read(k+'.json'))
    assert raw['quant']['exact_probs'] and raw['quant']['exact_tokens']
    for r in g.itertuples():
        u=raw['layer_tests'][r.layer]['patch'][r.patch]
        assert abs(r.dm-(u['margin']-raw['quant']['margin']))<1e-6
df=table('predictions')
assert len(df)==81216 and df[['truth','base','signed','absolute']].notna().all().all()
assert not df.duplicated(['case','metric','source','target','state']).any()
assert df.groupby('uid').fold.nunique().max()==1
splits=pd.read_csv(O/'splits.csv').set_index('key')
assert len(splits)==316 and not splits.overlap.any()
models=np.load(O/'models.npz',allow_pickle=False)
for (case,m,src,dst),g in df.groupby(['case','metric','source','target']):
    train=df[(df['case']==case)&(df.source==src)&(df.target==src)&(df.metric==m)]
    for f,test in g.groupby('fold'):
        s=train[train.fold!=f]
        assert not set(s.uid)&set(test.uid)
        key=f'{case}_{m}_{src}_{dst}_{f}'
        assert len(test)==splits.loc[key,'ntest'] and len(s)==splits.loc[key,'ntrain']
        if case=='144':continue
        X=test[['base']].to_numpy()
        X=np.c_[X,abs(test.effect1),abs(test.effect2)]
        if case=='168':
            u=table('inputs168').set_index('state').loc[test.state]
            X=np.c_[X,u.total_abs_k,u.total_abs_v]
        for name in ['absolute','signed']:
            k=key+'_'+name+'_'
            if name=='signed':X=np.c_[X,test.effect1,test.effect2]
            x=np.clip((X-models[k+'mean'])/models[k+'sd'],-6,6)
            hat=test.base+models[k+'intercept'][0]+(x-models[k+'center'])@models[k+'coef']
            assert np.allclose(hat,test[name],atol=1e-8)
assert all(np.isfinite(models[k]).all() for k in models.files)
tests=pd.read_csv(O/'sensitivity/expanded.csv',dtype={'case':str})
assert len(tests)==164 and (tests.holm_expanded>=tests.p).all()
for path in [O,O/'sensitivity']:
    task=pd.read_csv(path/'task_effects.csv.gz',index_col=0)
    res=pd.read_csv(path/'tests.csv',dtype={'case':str})
    for r in res.itertuples():
        s=task['/'.join([r.case,r.metric,r.source,r.target,r.contrast])].dropna()
        assert len(s)==r.tasks and np.isclose(s.mean(),r.gain)
counts=dict(states180=1674,tasks180=787,records168=88,unique168=78,contexts144=59,folds=len(splits),
            contrasts=len(tests),rows=len(df),models=sum(k.endswith('_coef') for k in models.files),status='PASS')
counts['sources']={f.name:sha(f) for f in [D/'h180_ab.zip',D/'h144_summary.zip',O/'H181_gram.npz',
    O.parent/'h168_diagnostics/H168_diagnostics88.zip',O.parent/'h180_results/decisions.csv.gz',H/'SHA256.txt']}
(O/'verification.json').write_text(json.dumps(counts,indent=2))
print(counts)

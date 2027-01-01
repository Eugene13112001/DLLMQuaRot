"""Independent checks for H180-A/B saved outputs. Run after stats.py."""
import json
import numpy as np
import pandas as pd
from extract import OUT, EXPECTED

def read(name):
    return pd.read_csv(OUT/name,dtype={'job':str})

def verify():
    if not __debug__:
        raise RuntimeError('Run without -O')
    meta=json.loads((OUT/'source.json').read_text())
    assert meta['sha256']==EXPECTED and meta['review']==0
    d=read('decisions.csv.gz')
    assert len(d)==meta['evaluations']==31806
    assert (d.groupby('job').size()==19).all()
    assert d.uid.nunique()==787 and d.groupby('uid').fold.nunique().max()==1
    assert d.P.eq(d.native_index!=d.native_bf_index).all()
    assert d['T'].eq(d.token_at_bf!=d.native_bf_token).all()
    assert d['any'].eq(d['T']|d.P).all()
    assert (d.native==d.P+2*d['T']).all()
    assert d.loc[d.arm=='BF','native'].sum()==0
    assert d.loc[d.arm=='BF','fp'].sum()==0
    native=d[d.arm=='native']
    base=native[native['mode']=='Q']
    assert base.depth.value_counts().sort_index().tolist()==[787,450,250,143,44]
    assert base.origin.value_counts().to_dict()=={'Q':619,'K':1055}
    assert int(base.pilot.sum())==40
    assert (base.groupby('uid').size()==5).sum()==42
    src=native[native['mode']==native.origin]
    assert len(src)==1674 and not src.tie.any() and not src.above.any()
    assert not d.loc[d.arm=='BF',['tie','above']].to_numpy().any()
    readout=read('summary.csv')
    assert (readout[['tp00','tp01','tp10','tp11']].sum(axis=1)==readout.n).all()
    recovery=read('recovery.csv')
    assert (recovery.baseline-recovery.after==recovery.net).all()
    assert (recovery.fixed-recovery.spoiled==recovery.net).all()
    assert (read('transitions.csv').groupby(['mode','arm']).n.sum()==1674).all()
    assert (read('components.csv').groupby(['mode','group','field']).n.sum()==1674).all()
    for r in recovery[recovery.scope=='all'].itertuples():
        x=d[d['mode']==r.mode].pivot(index='job',columns='arm',values=r.field)
        assert r.fixed==((x.native==1)&(x[r.arm]==0)).sum()
        assert r.spoiled==((x.native==0)&(x[r.arm]==1)).sum()
    qq=read('paired_quantizers.csv')
    assert (qq[['Q_only','K_only','both','neither']].sum(axis=1)==qq.n).all()
    geom=np.load(OUT/'layers.npz')
    assert geom['delta'].shape==(31806,36,2) and geom['kv'].shape==(3348,36,2,2,5)
    assert np.isfinite(geom['delta']).all() and (geom['delta'][d.arm=='BF']==0).all()
    tests=read('tests.csv')
    assert tests.groupby('family').size().to_dict()=={'A':43,'B':90}
    assert tests.test.is_unique and tests.holm.between(0,1).all() and (tests.holm>=tests.p).all()
    extra=read('posthoc.csv')
    assert len(extra)==2 and (extra.holm_expanded_A>=extra.holm_extra_2).all()
    for r in extra.itertuples():
        field=r.test.split('/')[-1]
        vals=tests.set_index('test').estimate
        assert np.isclose(r.estimate,vals['A/Q/K_only_minus_V_only/'+field]-vals['A/K/K_only_minus_V_only/'+field])
    task=pd.read_csv(OUT/'task_effects.csv',index_col=0)
    assert len(task)==787 and task.index.is_unique
    assert np.allclose(tests.estimate,task.mean().loc[tests.test],rtol=1e-8,atol=1e-10)
    for endpoint in ['P','T','any']:
        u=native.groupby(['uid','mode'])[endpoint].mean().unstack()
        assert np.allclose(task['A/Q_minus_K/'+endpoint],(u.Q-u.K).reindex(task.index))
    pred=read('predictions.csv.gz')
    assert len(pred)==1674*36 and not pred.duplicated(['job','source','target','model']).any()
    assert (pred.groupby(['source','target','model']).size()==1674).all()
    joined=pred.merge(native[['job','mode','native','uid','fold']],left_on=['job','target','uid','fold'],
                      right_on=['job','mode','uid','fold'],validate='m:1')
    assert len(joined)==len(pred) and (joined.label==joined.native).all()
    p=pred[['p00','p01','p10','p11']].to_numpy()
    assert (p>0).all() and np.allclose(p.sum(1),1)
    assert np.allclose(pred.logloss,-np.log(p[np.arange(len(p)),pred.label]))
    keys=['source','target','model']
    assert np.allclose(pred.groupby(keys+['uid']).logloss.mean().groupby(level=[0,1,2]).mean(),
                       read('transfer.csv').set_index(keys).task_logloss.sort_index())
    splits=read('splits.csv')
    assert len(splits)==20 and (splits.uid_overlap==0).all()
    assert (splits.train_uid+splits.test_uid==787).all()
    assert (splits.train_rows+splits.test_rows==1674).all()
    weights=np.load(OUT/'models.npz',allow_pickle=False)
    assert all(np.isfinite(weights[k]).all() for k in weights.files if not k.endswith('_columns'))
    assert sum(k.endswith('_w') for k in weights.files)==40
    check=dict(**meta,tests=len(tests),forecasts=len(pred),fold_splits=len(splits),status='PASS')
    (OUT/'validation.json').write_text(json.dumps(check,indent=2))
    print(check)

if __name__=='__main__':
    verify()

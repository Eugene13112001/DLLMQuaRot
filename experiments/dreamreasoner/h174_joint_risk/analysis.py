"""Audit the observable winner-reselection correction. No training or inference."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

o = Path('out/h174_joint_risk')
file = o/'states.csv.gz'
a = pd.read_csv(file, float_precision='round_trip')
assert len(a) == 56205 and not a.duplicated(['src','state','mode']).any()
retain = a.forced_both & ~a.tie_bf & ~a.tie_q & ~a.top_tied & a.same_rank & ~a.threshold_disagreement
d = a[retain].copy()
assert len(d) == 48310
assert (d.old_rank.eq(1) == d.top_changed.eq(0)).all()
d['both'] = d.top_changed*d.rank_changed
d['token_only'] = d.top_changed-d.both
d['position_only'] = d.rank_changed-d.both
d['neither'] = 1-d.top_changed-d.position_only
assert (d.rank_changed == (d.q_first < d.other)).all()
assert (d.definite <= d.possible).all() and (d.possible <= d.token_only).all()
assert (d.definite == ((d.q_first > d.other) & (d.upper < d.other))).all()
d['bounded'] = d.definite - d.rank_gained
d['one'] = 1
cols = ['one','neither','token_only','position_only','both','rank_changed','top_changed','definite','possible','rank_gained','bounded']
tasks = d.groupby(['mode','uid'])[cols].sum().reset_index()
tasks.to_csv(o/'by_task.csv',index=False)
a.assign(retain=retain).groupby(['src','mode']).agg(total=('src','size'), retained=('retain','sum'),
    forced=('forced_both','sum'),bf_ties=('tie_bf','sum'),q_ties=('tie_q','sum'),
    token_ties=('top_tied','sum'),rank_agreement=('same_rank','sum'),
    threshold_mismatch=('threshold_disagreement','sum')).to_csv(o/'filters.csv')
rng = np.random.default_rng(17401)
rows = []
for keys in [['mode'],['mode','gate'],['mode','src'],['mode','src','gate']]:
    for k,g in d.groupby(keys):
        b = g.groupby('uid')[cols].sum()
        w = rng.multinomial(len(b),np.ones(len(b))/len(b),size=10000)
        r = dict(src='all',gate='all',tasks=len(b),tasks_confirmed=int((b.definite>0).sum()),**b.sum().to_dict())
        r.update(zip(keys,k if isinstance(k,tuple) else (k,)))
        for denom in ['token_only','top_changed']:
            n = w @ b[denom].to_numpy()
            use = n > 0
            r[denom+'_replicates'] = int(use.sum())
            for bound in ['definite','possible']:
                x = (w @ b[bound].to_numpy())[use]/n[use]
                name = bound+'_of_'+denom
                r[name] = r[bound]/r[denom]
                r[name+'_lo'],r[name+'_hi'] = np.quantile(x,[.025,.975])
        rows.append(r)
pd.DataFrame(rows).to_csv(o/'summary.csv',index=False)
d.loc[d.possible.eq(1)].to_csv(o/'witnesses.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print(pd.DataFrame(rows).iloc[:2].T)
(o/'audit.json').write_text(json.dumps(dict(seed=17401,draws=10000,raw=len(a),strict=len(d),
    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),cluster='uid across sources',modes={'Q':'QuMix','K':'dLLM-KVQ'},
    original={s:hashlib.sha256((o.parent/'h172_offline'/f'{s}.csv.gz').read_bytes()).hexdigest() for s in ('H64','H84')}),indent=2))

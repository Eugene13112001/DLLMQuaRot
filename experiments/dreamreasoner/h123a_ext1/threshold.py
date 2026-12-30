"""Frozen H123-B threshold applied to selected H123-A forks. No fitting."""
import sys
import zipfile
import json
from itertools import islice
from pathlib import Path
from fractions import Fraction

import pandas as pd
from analyze import sha, stream, paired

base = Path(__file__).resolve().parent
arch = Path(sys.argv[1])
assert sha(arch.read_bytes()) == '80e8083acc7a88203663ed2e5e5b8120fbeb64fa893657f1642c547797d5b0e7'
d = pd.read_csv(base / 'results/forks.csv')
conf = {}
with zipfile.ZipFile(arch) as z:
    for j in json.loads(z.read('plan.json'))['plan']:
        fid = j['fid']
        for arm in 'ABCE':
            trace = z.read(f'results/{fid}_{arm}/trace.jsonl.gz')
            b, s, q, c, h, t, p, w = next(islice(stream(trace), j['n'] - 1, None))
            assert (b,s,q)==(j['block'],j['step'],[j['A']])
            assert p[h.index(j['A'])]==max(p)
            assert conf.setdefault(fid,max(p)) == max(p)
assert len(d)==len(conf)==37 and set(d.fid)==set(conf)
d['confidence'] = d.fid.map(conf)
d['defer'] = d.confidence <= 0.30
d['policy'] = d.B.where(d.defer,d.A)
d['vs_A'] = d.policy-d.A
d['vs_B'] = d.policy-d.B
d['uid_n'] = d.groupby('uid').uid.transform('size')
out = Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
d.to_csv(out/'confidence_forks.csv',index=False)
rows = []
for k, sel in [('all',d),('BF_B',d[d.ref=='B']),('Pure_B',d[(d.ref=='B') & (d.kind=='Pure')]),
               ('Mixed_B',d[(d.ref=='B') & (d.kind=='Mixed')])]:
    for q,g in [('both',sel),*sel.groupby('mode')]:
        for name,sub in [('all',g),('low',g[g.defer]),('higher',g[~g.defer])]:
            if sub.empty:
                continue
            row = dict(sample=k,quant=q,group=name,n=len(sub),tasks=sub.uid.nunique(),
                       A=sub.A.sum(),B=sub.B.sum(),policy=sub.policy.sum(),swaps=sub.defer.sum(),
                       gains=(sub['B-A']==1).sum(),losses=(sub['B-A']==-1).sum())
            for metric in ('B-A','vs_A','vs_B'):
                vals=[Fraction(int(x.sum()),len(x)) for _,x in sub.groupby('uid')[metric]]
                for key,val in paired(vals).items():
                    row[metric+'_'+key]=val
            rows.append(row)
s=pd.DataFrame(rows)
s.to_csv(out/'confidence_summary.csv',index=False)
print(s.loc[(s['quant']=='both')|(s.group=='all'),['sample','quant','group','n','tasks','A','B','policy','swaps','gains','losses','B-A_p','vs_A_p','vs_B_p']].round(4).to_string(index=False))

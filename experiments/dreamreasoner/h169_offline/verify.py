"""Independent replay of H35 arithmetic decisions using the actual saved native selection lists."""
import pandas as pd, gzip,orjson as js,hashlib
from pathlib import Path
from collections import Counter
d=Path('out/h169_offline')
root=next((Path.home()/'Downloads').glob('dream_h35_bf*'))
s=pd.read_json(d/'scan.jsonl.gz',lines=True,compression='gzip',dtype={'key':str})
a=s[(s.src=='H35')&(s.pair=='direct')]
q=Counter();wrong=[]
for k,g in a.groupby('key'):
    steps=set(g.step);sub={}
    for line in gzip.open(root/(k+'.jsonl.gz')):
        x=js.loads(line)
        if x['n'] in steps:sub[x['n']]=x
    for r in g.itertuples():
        x=sub[r.step]
        j=x['hidden'].index(r.slot)
        assert r.qt==x['tokens'][j] and r.bt==x['bf_tokens'][j]
        assert abs(r.qc-x['probs'][j])<1e-8 and abs(r.bc-x['bf_probs'][j])<1e-8
        q['checked']+=1
        for tag,selection,now in [('q','q',r.q_now),('b','bf_native',r.b_now)]:
            if (r.slot in x[selection])!=now:
                q[tag+'_mismatch']+=1
                wrong.append(dict(key=k,step=r.step,slot=r.slot,tag=tag,selected=x[selection],now=now))
        if r.pending and (r.slot in x['q'] or r.slot in x['bf_native']):
            q['active']+=1
            q['native_wrong']+=int(r.slot in x['q'] and x['tokens'][j]!=r.target)
            q['bf_wrong']+=int(r.slot in x['bf_native'] and x['bf_tokens'][j]!=r.target)
print(q,wrong[:3])
(d/'verification.json').write_bytes(js.dumps(dict(counts=q,mismatches=wrong),option=js.OPT_INDENT_2))
assert len(a)==q['checked']>0

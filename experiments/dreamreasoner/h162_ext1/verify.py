import sys,json,hashlib,gzip
from pathlib import Path
from collections import Counter
import numpy as np
assert __debug__
root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root))
import worker
for f,h in json.loads((root/'manifest.json').read_bytes()).items():assert worker.sha(root/f)==h,f
jobs=worker.jobs(root)
assert len(jobs)==2243
counts=Counter();arms={};proof=set();needed=set()
for r in worker.read(root,'records.jsonl.gz'):
    k=r['job'];a=jobs[k]
    assert (a['mode'],a['uid'],a['tokens'],a['probs'])==(r['mode'],r['uid'],r['tokens'],r['probs'])
    assert r['L']<r['R'] and {r['L'],r['R']}<=set(a['hidden'])
    counts[r['arm']]+=1
    needed.add(r['trace']);proof.add(k)
    if r['family']=='fork':
        assert arms.setdefault(r['id'],k)==k
assert counts==dict(O=366,A=3670,B=3670) and proof==set(jobs)
for dig,*rest in worker.read(root,'traces.jsonl.gz'):needed.remove(dig)
assert not needed
for a in jobs.values():
    assert len(a['prompt_ids'])>0 and a['position_start']>=32
    assert a['true_prompt_length']>=len(a['prompt_ids'])
    assert a['position_start']+32<=a['true_prompt_length']+24576+31
print('H162 verified',counts,'states',len(jobs),Counter(a['mode'] for a in jobs.values()),'raw GiB',sum(worker.raw_size(a) for a in jobs.values())/2**30)

"""Only produce a manifest. Empty cells mean no reference in the selected pilot."""
import json,gzip,hashlib,sys,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
inputs={}
for a in map(json.loads,gzip.open(D/'replay64.jsonl.gz')):
    u=inputs.setdefault(a['input_sha'],dict(input_sha=a['input_sha'],pair=a['pair'],source_id=a['pilot_id'],
             position_start=a['position_start'],history_blocks=(a['position_start']-a['prefill'])//32,Q='',K=''))
    assert u[a['mode']]==''
    u[a['mode']]=a['pilot_id']
with (D/'matched_inputs.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=next(iter(inputs.values())).keys());w.writeheader();w.writerows(inputs.values())
out=dict(input_count=len(inputs),recorded=64,paired=sum(bool(a['Q'] and a['K']) for a in inputs.values()),
         extra_for_cross=2*len(inputs)-64,model_executed=False,python=sys.version.split()[0],numpy=np.__version__,
         input_files={})
for k in ['inventory.csv','pilot64.csv','anchors.csv','replay64.jsonl.gz','anchors_bf16.npz','protocol.json','matched_inputs.csv','agreement.csv','coverage.csv','classes.csv','gates.csv.gz','eligible.csv.gz']:
    with (D/k).open('rb') as f:out['input_files'][k]=hashlib.file_digest(f,'sha256').hexdigest()
print(out['input_count'],out['paired'],out['extra_for_cross'])
(D/'validation.json').write_text(json.dumps(out,indent=2),encoding='utf8')

from pathlib import Path
import json,gzip,torch
def load(folder):
    d=Path(folder)
    m=json.loads((d/'meta.json').read_bytes())
    shape=m['shape']
    states=torch.from_file(str(d/'hidden.bf16'),shared=False,size=shape[0]*4*32*shape[-1],dtype=torch.bfloat16).reshape(shape) if shape[0] else torch.empty(shape,dtype=torch.bfloat16)
    with gzip.open(d/'trace.jsonl.gz','rt') as s:
        for line in s:
            x=json.loads(line)
            if x['h64_index'] is not None:
                yield x,states[x['h64_index']]

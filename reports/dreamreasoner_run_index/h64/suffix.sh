put64 read64.py <<'LOAD64'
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
LOAD64
bash -n "$o/queue64.sh"
"$py" -I -m py_compile "$o/pilot64.py" "$o/split64.py" "$o/sources.py" "$o/watch64.py" "$o/read64.py"
if [[ -f "$o/FINISHED" ]]; then cat "$o/summary.txt"; exit 0; fi
log=$(mktemp "$o/queue_XXXXXX.log")
nohup "$py" -I -u "$o/watch64.py" bash "$o/queue64.sh" "$py" "$o" "$a" "$r" "$locks" 9>&9 </dev/null >"$log" 2>&1 &
pid=$!
echo "H64 PID=$pid | GPU 0-6 Default only | cap=24576"
echo "Log=$log | status=$o/summary.txt | index=$o/index.json"
echo "Data=$o | stop below 20 GiB | monitor: tail -f $log"
sleep 4
tail -n 10 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
)

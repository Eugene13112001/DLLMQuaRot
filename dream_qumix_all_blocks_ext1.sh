(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]] || { echo 'Use ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
pilot=out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1
out=out/diagnostics/dream_aime_qumix_b32_all_blocks_v1
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo 'Queue already running'; exit 0; }
test -x "$py"
test -s "$pilot/calibration.pt"
for i in {60..89}; do test -s "$pilot/item_$i.json"; done
python3 - "$pilot" "$out" <<'BUILD'
import hashlib
import sys
from pathlib import Path

pilot, out = map(Path, sys.argv[1:])
paths = sorted(pilot.glob("runner_*.py"))
versions = {p.read_text(encoding="utf-8") for p in paths}
if len(versions) != 1:
    raise SystemExit(f"Expected one distinct pilot implementation: {paths}")
s = versions.pop()
def replace(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("Unexpected pilot source near: " + old[:110])
    s = s.replace(old, new)

replace('OUT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")',
        f'PILOT = Path({str(pilot)!r})\nOUT = Path({str(out)!r})')
replace('return 0 <= position < length and (position < 2048 or 6144 <= position < 8192)',
        'return 0 <= position < length')
replace('ref = json.loads((SRC / f"item_{idx}.json").read_text())',
        'ref = json.loads((PILOT / f"item_{idx}.json").read_text())\n'
        '    if ref["id"] != idx or ref["matches_reference"] is not True or ref["revision"] != REV:\n'
        '        raise ValueError(f"Invalid reference {idx}")')
replace('selected = (0 <= offset < 2048 or 6144 <= offset < 8192) and (offset // 32) % 4 == 0',
        'selected = block.shape[1] == 32 and offset + 32 > 0 and offset < ref["gen_tokens"]')
replace('states, rows, sampled = [], [], []','states, rows, sampled = [], [], []\n    visited = set()')
replace('states.append(block.clone())','visited.add(offset)\n            states.append(block.clone())')
replace('fill.append(32)', 'fill.append(int(block.ne(mask).sum()))')
replace('row = dict(offset=offset+pos,', 'row = dict(block_offset=offset, offset=offset+pos,')
replace('sampled_blocks=sampled, probes=rows', 'sampled_blocks=sampled, visited_blocks=sorted(visited), prompt_tokens=n, probes=rows')
replace('params = calibrate(model, tok)', 'params = torch.load(PILOT / "calibration.pt", map_location="cuda", weights_only=True)')
dest = out / 'run.py'
compile(s, str(dest), 'exec')
if dest.exists() and dest.read_text(encoding='utf-8') != s:
    raise SystemExit("Different existing runner in this output directory")
dest.write_text(s, encoding='utf-8')
print("Source pilot:", paths[0], "new runner SHA256:", hashlib.sha256(s.encode()).hexdigest())
BUILD
cat > "$out/report.py" <<'REPORT'
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])
rows = []
groups = defaultdict(list)
for i in range(60, 90):
    path = d / f"item_{i}.json"
    if not path.exists():
        continue
    r = json.loads(path.read_text())
    assert r['matches_reference'] and r['id'] == i
    n, length = r['prompt_tokens'], r['gen_tokens']
    probes = {p['block_offset']:p for p in r['probes']}
    assert len(probes) == len(r['probes'])
    visited, sealed = set(r['visited_blocks']), set(r['sampled_blocks'])
    residues = {x % 32 for x in visited}
    if len(residues) > 1 or not set(probes) <= sealed <= visited:
        raise ValueError(f"Inconsistent native block offsets for ID {i}")
    first = -((-next(iter(residues))) % 32) if residues else -(n % 32)
    for j, start in enumerate(range(first, length, 32), 1):
        p = probes.get(start)
        status = ('paired' if p else 'no_eligible_pair' if start in sealed else
                  'no_store_snapshot' if start in visited else 'no_denoise_snapshot')
        for stage in ('early','late'):
            row = dict(id=i, block=j, start=max(start,0), end=min(start+32,length),
                       gen_tokens=length, stage=stage, status=status, offset=None,
                       fill=None, token=None, bf_top=None, qm_top=None, bf_p=None, qm_p=None)
            if p:
                b, q = p[stage+'_bf16'], p[stage+'_qumix']
                row.update(offset=p['offset'], fill=p[stage+'_fill'], token=p['token'],
                           bf_top=b['top'], qm_top=q['top'], bf_p=b['p'], qm_p=q['p'])
            rows.append(row)
            groups[j,stage].append(row)
summary = []
for (j,stage), group in sorted(groups.items()):
    paired = [r for r in group if r['status']=='paired']
    restored = [r for r in paired if r['bf_top']==r['token']]
    both = [r for r in restored if r['qm_top']==r['token']]
    risk = [r for r in both if r['bf_p']>=.9]
    changed = sum(r['qm_top']!=r['token'] for r in restored)
    down = sum(r['qm_p']<.9 for r in risk)
    summary.append(dict(block=j, stage=stage, reached=len(group), paired=len(paired),
                        bf_restored=len(restored), changed=changed,
                        changed_pct=100*changed/len(restored) if restored else None,
                        both_restored=len(both),
                        mean_loss_pp=100*sum(r['bf_p']-r['qm_p'] for r in both)/len(both) if both else None,
                        at_risk=len(risk), down=down, down_pct=100*down/len(risk) if risk else None))
for name,data in [('per_id_block.csv',rows),('by_block.csv',summary)]:
    if data:
        path=d/name
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        tmp.replace(path)
print("Verified IDs:", len({r['id'] for r in rows}), "block/stage rows:", len(rows))
REPORT
log="$out/queue_$(date -u +%Y%m%d_%H%M%S).log"
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
while :; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}
    if (( free >= 40960 )) && CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()' >/dev/null 2>&1; then
      export CUDA_VISIBLE_DEVICES="$uuid"
      echo "GPU=$uuid"
      "$py" -u "$out/run.py"
      python3 "$out/report.py" "$out"
      exit 0
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for 40 GiB"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

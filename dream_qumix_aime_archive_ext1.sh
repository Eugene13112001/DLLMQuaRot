(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]] || { echo 'Use ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
pilot=out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1
out=out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1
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
s=s.replace('PILOT / f"item_{idx}.json"', 'REFS / f"item_{idx}.json"')
s=s.replace('ref["matches_reference"] is not True or ', '')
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
year=int(sys.argv[2])
manifest=json.loads(Path(sys.argv[3]).read_text())
for task in manifest["rows"]:
    if task["year"]!=year: continue
    i=task["id"]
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
            row = dict(year=year,part=task["part"],problem_number=task["number"],id=i, block=j, start=max(start,0), end=min(start+32,length),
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
    summary.append(dict(year=year,block=j, stage=stage, reached=len(group), paired=len(paired),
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
cat > "$out/prepare.py" <<'PREPARE'
import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import sys
root=Path(sys.argv[1])
dest=root/"manifest.json"
if dest.exists():
    manifest=json.loads(dest.read_text())
else:
    archive="Pandores/aime-1983-2025"
    latest="math-ai/aime26"
    revisions={archive:"8836c8d579b5b303336c0ce12b91288ee2a8b0cf",latest:"79037aebdb6580008fb960d17cb21fd3099083e3"}
    catalog={}
    def add(year,part,number,problem,answers):
        if not problem or not problem.strip() or not answers:
            raise ValueError(f"Incomplete problem: {year} {part} {number}")
        key=(year,part,number)
        if key in catalog:
            raise ValueError(f"Duplicate archive key: {key}")
        catalog[key]=dict(year=year,part=part,number=number,problem=problem,gold=sorted(set(map(int,answers))))
    for r in load_dataset(archive,revision=revisions[archive],split="train"):
        y=int(r["year"])
        if y!=2024:
            add(y,r["part"] or "AIME",int(r["index"]),r["problem"],
                [r["answer"]]+(r["all_answers"] or []) if r["answer"] is not None else r["all_answers"])
    file=hf_hub_download(latest,"aime2026.jsonl",revision=revisions[latest],repo_type="dataset")
    for line in Path(file).read_text().splitlines():
        r=json.loads(line)
        i=int(r["id"])
        if not 1<=i<=30: raise ValueError(i)
        add(2026,"AIME I" if i<=15 else "AIME II",(i-1)%15+1,r["problem"],[r["answer"]])
    for i in range(60,90):
        r=json.loads(Path(f"out/aime2024/sdar8b_b32_bf16_t09_g16384/item_{i}.json").read_text())
        add(2024,"original",i,r["problem"],[r["gold"]])
    rows=[]
    for key,r in sorted(catalog.items()):
        r["id"]=r["number"] if r["year"]==2024 else len(rows)+1000
        rows.append(r)
    counts=Counter(r["year"] for r in rows)
    expected={y:15 if y<2000 else 30 for y in range(1983,2027)}
    if counts!=expected: raise ValueError(f"Unexpected coverage: {sorted(counts.items())}")
    manifest=dict(revisions=revisions,rows=rows)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,ensure_ascii=False))
    tmp.replace(dest)
print("Archive:",len(manifest["rows"]),"tasks;",sorted(Counter(r["year"] for r in manifest["rows"]).items()),flush=True)
PREPARE
cat > "$out/archive.py" <<'ARCHIVE'
import sys, json, hashlib, fcntl, subprocess
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import run as probe

root=Path(sys.argv[1])
rows=json.loads((root/"manifest.json").read_text())["rows"]
old=Path("out/diagnostics/dream_aime_qumix_b32_all_blocks_v1")
pilot=probe.PILOT
params=torch.load(pilot/"calibration.pt",map_location="cuda",weights_only=True)
digest=hashlib.sha256((pilot/"calibration.pt").read_bytes()).hexdigest()
full2024=Path("out/aime2024/dreamreasoner8b_b32_qumix_t09_g16384_full_v1")
for i in range(60,90):
    if json.loads((full2024/f"item_{i}.json").read_text())["calibration_sha256"]!=digest:
        raise ValueError("Calibration differs from the 2024 run")
opts=dict(revision=probe.REV,trust_remote_code=True,local_files_only=True)
tok=AutoTokenizer.from_pretrained(probe.MODEL,**opts)
model=AutoModelForCausalLM.from_pretrained(probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
base=json.loads((pilot/"item_60.json").read_text())
problem=next(r["problem"] for r in rows if r["id"]==60)
assert base["prompt"].count(problem)==1
prefix,suffix=base["prompt"].split(problem)
years=sorted({r["year"] for r in rows},reverse=True)
# Existing 2024 jobs can finish while recent years are processed.
years.remove(2024)
years.insert(2,2024)

@torch.inference_mode()
def reference(row, path):
    prompt=prefix+row["problem"]+suffix
    inputs=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    seq=model.block_diffusion_generate(input_ids=inputs,max_new_tokens=16384,block_length=32,
        temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    tokens=seq.sequences[0,inputs.shape[1]:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    end=next((j for j,t in enumerate(tokens) if t in stops),len(tokens))
    probe.save(path,dict(id=row["id"],revision=probe.REV,prompt=prompt,token_ids=tokens[:end],
        gen_tokens=end,nfe=int(seq.nfe),eos=end<len(tokens),year=row["year"],gold=row["gold"]))

with torch.inference_mode():
    for year in years:
        year_rows=[r for r in rows if r["year"]==year]
        dst=old if year==2024 else root/str(year)
        dst.mkdir(parents=True,exist_ok=True)
        with (dst/"queue.lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if year != 2024: raise
                print("2024 already owned by separate queue; see",dst,flush=True)
                continue
            refs=pilot if year==2024 else dst/"bf16"
            refs.mkdir(exist_ok=True)
            probe.OUT=dst
            probe.REFS=refs
            for row in year_rows:
                i=row["id"]
                path=refs/f"item_{i}.json"
                if not path.exists():
                    if year==2024: raise FileNotFoundError(path)
                    print("BF16",year,i,flush=True)
                    reference(row,path)
                print("Probe",year,i,flush=True)
                probe.run(model,tok,params,i)
            subprocess.run([sys.executable,str(root/"report.py"),str(dst),str(year),str(root/"manifest.json")],check=True)
print("Archive worker finished; 2024 verified files:",len(list(old.glob("item_*.json"))),"/30",flush=True)
ARCHIVE
log="$out/queue_$(date -u +%Y%m%d_%H%M%S).log"
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$py" -u "$out/prepare.py" "$out"
while :; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}
    if (( free >= 40960 )) && CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()' >/dev/null 2>&1; then
      export CUDA_VISIBLE_DEVICES="$uuid"
      echo "GPU=$uuid"
      "$py" -u "$out/archive.py" "$out"
      exit 0
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for 40 GiB"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

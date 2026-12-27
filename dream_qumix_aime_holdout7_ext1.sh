(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]] || { echo 'Use ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
pilot=out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1
out=out/aime2019_2026/dream_qumix_b32_t09_g16384_holdout7_v1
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

# Start from the exact full runner used in the verified 2024 cache audit.
source_dir=Path("out/aime2024/dreamreasoner8b_b32_qumix_t09_g16384_full_v1")
matches=[p for p in source_dir.glob("runner_*.py") if hashlib.sha256(p.read_bytes()).hexdigest()=="d4caf33aa27a86709fa6b8c09963e12e35790a2299b9f016e3b881e929d1d9e4"]
if not matches:
    raise SystemExit("Missing audited 2024 full runner")
s=matches[0].read_text()
replace("if selected(offset):","if block.shape[1] == 32 and offset + 32 > 0:")
replace("if (offset+p)//2048 == offset//2048","if offset+p >= 0")
replace("if t in self.stops),32)", "if offset+j >= 0 and t in self.stops),32)")
replace("row = dict(offset=offset+pos,", "row = dict(block_offset=offset, offset=offset+pos,")
dest=out/"quant_runner.py"
compile(s,str(dest),"exec")
if dest.exists() and dest.read_text()!=s:
    raise SystemExit("Existing full runner differs")
dest.write_text(s)
BUILD
cat > "$out/prepare.py" <<'PREPARE'
import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import sys
root=Path(sys.argv[1])
dest=root/"manifest.json"
archive_catalog=Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1/manifest.json")
if not dest.exists() and archive_catalog.exists():
    import shutil
    tmp=dest.with_suffix(".tmp")
    shutil.copyfile(archive_catalog,tmp)
    tmp.replace(dest)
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
assert manifest["revisions"]=={"Pandores/aime-1983-2025":"8836c8d579b5b303336c0ce12b91288ee2a8b0cf","math-ai/aime26":"79037aebdb6580008fb960d17cb21fd3099083e3"}
print("Archive:",len(manifest["rows"]),"tasks;",sorted(Counter(r["year"] for r in manifest["rows"]).items()),flush=True)
PREPARE
cat > "$out/reports.py" <<'REPORTS'
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

def write_csv(path, records):
    if not records:
        return
    temp = path.with_suffix(".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temp, "wt", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)

class Reports:
    def __init__(self, root):
        self.root = root
        self.items = []
        self.blocks = defaultdict(lambda: [0]*8)

    def add(self, task, ref, bf, qm, after, scorer):
        i = task["id"]
        gold = task["gold"]
        year = task["year"]
        if (not bf["matches_reference"] or bf["token_ids"] != ref["token_ids"]
                or not len(qm["token_ids"]) == qm["qumix_tokens"]
                or qm["bf16_nfe"] != ref["nfe"] or qm["bf16_tokens"] != ref["gen_tokens"]):
            raise ValueError(f"Invalid matched result {i}")
        a, b = qm["bf16_nfe"], qm["qumix_nfe"]
        u, v = qm["bf16_tokens"], qm["qumix_tokens"]
        pred = scorer(bf["text"],after)
        if (pred, scorer(qm["text"], after)) != (qm["bf16_pred"], qm["qumix_pred"]):
            raise ValueError(f"Scorer mismatch {i}")
        self.items.append(dict(year=year,part=task["part"],number=task["number"],id=i,
            accepted_answers=",".join(map(str,gold)), bf16_pred=pred,qumix_pred=qm["qumix_pred"],
            bf16_correct=int(pred in gold),qumix_correct=int(qm["qumix_pred"] in gold),
            bf16_tokens=u,qumix_tokens=v,delta_tokens=v-u,bf16_nfe=a,qumix_nfe=b,
            delta_nfe=b-a,tax_pct=100*(b-a)/a, bf16_eos=ref["eos"],qumix_eos=qm["eos"],
            diagnostic_calls_qumix=qm["diagnostic_calls"]))
        records=[]
        for trajectory, obj, length in (("bf16",bf,u),("qumix",qm,v)):
            probes={p["block_offset"]:p for p in obj["probes"]}
            if len(probes)!=len(obj["probes"]): raise ValueError(f"Duplicate probe {i}")
            if trajectory=="bf16":
                sealed=set(obj["sampled_blocks"])
                visited=set(obj["visited_blocks"])
            else:
                sealed={x["offset"] for x in qm["blocks"] if x["denoise_steps"]}
                visited=sealed
            starts=set(range(-(bf["prompt_tokens"]%32), length, 32)) if length else set()
            if not set(probes)<=starts: raise ValueError(f"Unexpected block alignment {i}")
            for j,offset in enumerate(sorted(starts),1):
                p=probes.get(offset)
                status=("paired" if p else "no_eligible_pair" if offset in sealed else
                        "no_store_snapshot" if offset in visited else "no_denoise_snapshot")
                for stage in ("early","late"):
                    row=dict(year=year,part=task["part"],number=task["number"],id=i,
                        trajectory=trajectory,block=j,start=max(0,offset),end=min(offset+32,length),
                        stage=stage,status=status,offset=None,fill=None,original=None,bf_top=None,
                        qumix_top=None,bf_p=None,qumix_p=None)
                    counts=[1,0,0,0,0,0,0,0.]
                    if p:
                        x,y=p[stage+"_bf16"],p[stage+"_qumix"]
                        t=p["token"]
                        restored=x["top"]==t
                        both=restored and y["top"]==t
                        risk=both and x["p"]>=.9
                        row.update(offset=p["offset"],fill=p[stage+"_fill"],original=t,
                            bf_top=x["top"],qumix_top=y["top"],bf_p=x["p"],qumix_p=y["p"])
                        counts=[1,1,int(restored),int(restored and not both),int(both),
                                int(risk),int(risk and y["p"]<.9),100*(x["p"]-y["p"]) if both else 0.]
                    for cohort in (str(year),"ALL"):
                        acc=self.blocks[cohort,trajectory,j,stage]
                        for k,num in enumerate(counts): acc[k]+=num
                    records.append(row)
        write_csv(self.root/f"blocks_{i}.csv.gz",records)

    def flush(self):
        if not self.items:return
        write_csv(self.root/"per_id.csv",self.items)
        rows=[]
        for year in ["ALL"]+sorted({str(r["year"]) for r in self.items}):
            group=[r for r in self.items if year=="ALL" or str(r["year"])==year]
            totals={k:sum(r[k] for r in group) for k in ("bf16_correct","qumix_correct","bf16_nfe","qumix_nfe","bf16_tokens","qumix_tokens")}
            z=totals
            rows.append(dict(year=year,n=len(group),**z,
                bf16_accuracy_pct=100*z["bf16_correct"]/len(group),
                qumix_accuracy_pct=100*z["qumix_correct"]/len(group),
                delta_accuracy_pp=100*(z["qumix_correct"]-z["bf16_correct"])/len(group),
                tax_pct=100*(z["qumix_nfe"]/z["bf16_nfe"]-1),
                mean_delta_nfe=(z["qumix_nfe"]-z["bf16_nfe"])/len(group),
                bf16_mean_tokens=z["bf16_tokens"]/len(group),qumix_mean_tokens=z["qumix_tokens"]/len(group),
                bf16_nfe_per100=100*z["bf16_nfe"]/max(1,z["bf16_tokens"]),
                qumix_nfe_per100=100*z["qumix_nfe"]/max(1,z["qumix_tokens"])))
        write_csv(self.root/"summary.csv",rows)
        blocks=[]
        for (year,traj,j,stage),(n,nprobe,nr,ch,both,risk,down,loss) in sorted(self.blocks.items()):
            blocks.append(dict(year=year,trajectory=traj,block=j,stage=stage,reached=n,
                probed=nprobe,bf_restored=nr,changed=ch,changed_pct=100*ch/nr if nr else None,
                both_restored=both,mean_loss_pp=loss/both if both else None,
                at_risk=risk,down=down,down_pct=100*down/risk if risk else None))
        write_csv(self.root/"by_block.csv",blocks)
REPORTS
cat > "$out/worker.py" <<'WORKER'
import fcntl
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import run as probe
import quant_runner as full
from reports import Reports

root=Path(sys.argv[1])
archive=Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1")
archive.mkdir(exist_ok=True,parents=True)
all_rows=full.read(root/"manifest.json")["rows"]
years=(2026,2025,2023,2022,2021,2020,2019)
tasks=[r for year in years for r in all_rows if r["year"]==year]
assert len(tasks)==len({r["id"] for r in tasks})==210
assert all(sum(r["year"]==year for r in tasks)==30 for year in years)
cal=probe.PILOT/"calibration.pt"
digest=hashlib.sha256(cal.read_bytes()).hexdigest()
assert digest=="ebef7df3b6be8a68fa0427c44cea37292b5e1504f882891b79c86881dbb16298"
after_values=set()
for i in range(60,90):
    saved=full.read(full.OUT/f"item_{i}.json")
    assert saved["calibration_sha256"]==digest and saved["revision"]==probe.REV
    after_values.add(saved["after_think"])
assert len(after_values)==1
after=after_values.pop()
p60=full.read(probe.PILOT/"item_60.json")["prompt"]
problem60=next(r["problem"] for r in all_rows if r["id"]==60)
assert p60.count(problem60)==1
prefix,suffix=p60.split(problem60)
resources=None

def load():
    global resources
    if resources is None:
        opts=dict(revision=probe.REV,trust_remote_code=True,local_files_only=True)
        tok=AutoTokenizer.from_pretrained(probe.MODEL,**opts)
        model=AutoModelForCausalLM.from_pretrained(probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
        params=torch.load(cal,map_location="cuda",weights_only=True)
        assert len(params)==len(model.model.layers)
        resources=model,tok,params
    return resources

def reference(row,prompt,path):
    model,tok,_=load()
    inputs=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    seq=model.block_diffusion_generate(input_ids=inputs,max_new_tokens=16384,block_length=32,
        temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    tokens=seq.sequences[0,inputs.shape[1]:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    end=next((j for j,t in enumerate(tokens) if t in stops),len(tokens))
    full.save(path,dict(id=row["id"],revision=probe.REV,prompt=prompt,token_ids=tokens[:end],
        gen_tokens=end,nfe=int(seq.nfe),eos=end<len(tokens),year=row["year"],gold=row["gold"]))

@contextmanager
def producer_slot():
    # The older archive worker owns this lock from before selecting a GPU to exit.
    with (archive/"queue.lock").open("a") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True

def checked_ref(row,prompt,path):
    ref=full.read(path)
    if (ref["id"],ref["revision"],ref["prompt"],ref["year"],ref["gold"])!=(
            row["id"],probe.REV,prompt,row["year"],row["gold"]):
        raise ValueError(f"Incompatible saved BF16 baseline: {path}")
    if len(ref["token_ids"])!=ref["gen_tokens"] or ref["nfe"]<=0:
        raise ValueError(f"Invalid BF16 length or NFE: {path}")
    return ref

def process(row):
    i=row["id"]
    prompt=prefix+row["problem"]+suffix
    dst=archive/str(row["year"])
    refs=dst/"bf16"
    refs.mkdir(parents=True,exist_ok=True)
    refpath=refs/f"item_{i}.json"
    bpath=dst/f"item_{i}.json"
    if not (refpath.exists() and bpath.exists()):
        with producer_slot() as own:
            if not own:
                return False
            with (dst/"queue.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not refpath.exists():
                    print("BF16 baseline",row["year"],i,flush=True)
                    reference(row,prompt,refpath)
                checked_ref(row,prompt,refpath)
                if not bpath.exists():
                    print("BF16 trajectory probes",row["year"],i,flush=True)
                    probe.OUT,probe.REFS=dst,refs
                    model,tok,params=load()
                    probe.run(model,tok,params,i)
    ref=checked_ref(row,prompt,refpath)
    bf=full.read(bpath)
    if (bf["id"],bf["prompt"],bf["revision"],bf["block"],bf["threshold"],bf["key_budget"],bf["value_bits"])!=(
            i,prompt,probe.REV,32,.9,1.5,2) or not bf["matches_reference"] or bf["token_ids"]!=ref["token_ids"]:
        raise ValueError(f"Invalid archive replay: {bpath}")
    qpath=root/f"qumix_{i}.json"
    if not qpath.exists():
        print("Full QuMix trajectory + probes",row["year"],i,flush=True)
        model,tok,params=load()
        b=dict(id=i,prompt=prompt,gold=row["gold"][0],pred=full.answer(bf["text"],after),
               tokens=ref["gen_tokens"],nfe=ref["nfe"])
        qm=full.generate(model,tok,params,b,after,digest)
        qm.update(year=row["year"],accepted_answers=row["gold"],probe_policy="every_native_block_v1",
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        qm["qumix_correct"]=int(qm["qumix_pred"] in row["gold"])
        qm["bf16_correct"]=int(qm["bf16_pred"] in row["gold"])
        full.save(qpath,qm)
    qm=full.read(qpath)
    if (qm["id"],qm["year"],qm["accepted_answers"],qm["revision"],qm["calibration_sha256"],qm["after_think"],
        qm["block"],qm["threshold"],qm["probe_policy"],qm["prompt_sha256"])!=(
        i,row["year"],row["gold"],probe.REV,digest,after,32,.9,"every_native_block_v1",hashlib.sha256(prompt.encode()).hexdigest()):
        raise ValueError(f"Incompatible QuMix result: {qpath}")
    reports.add(row,ref,bf,qm,after,full.answer)
    return True

reports=Reports(root)
pending=list(tasks)
with torch.inference_mode():
    while pending:
        waiting=[]
        for row in pending:
            if process(row):
                reports.flush()
                print(f"Paired {len(reports.items)}/210 | {row['year']} {row['part']} #{row['number']}",flush=True)
            else:
                waiting.append(row)
        if waiting and len(waiting)==len(pending):
            print("Archive owns remaining BF16 inputs; releasing GPU and waiting",flush=True)
            sys.exit(75)
        pending=waiting
print("Verified all 210 paired tasks; pilot 2024 excluded.",flush=True)
WORKER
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
    if (( free >= 49152 )) && CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()' >/dev/null 2>&1; then
      echo "GPU=$uuid"
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "Worker log: $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/worker.py" "$out" >"$attempt" 2>&1; then
        exit 0
      else
        status=$?
        tail -n 8 "$attempt"
        if (( status != 75 )) && ! grep -Eq '^torch\.(cuda\.)?OutOfMemoryError: CUDA out of memory' "$attempt"; then exit "$status"; fi
        break
      fi
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for GPU (48 GiB) or existing archive inputs"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

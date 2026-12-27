#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Run on ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
src="$PWD/out/aime2019_2026/dream_qumix_decodecal64x512_g128_b32_aime8_v2"
previous="$PWD/out/aime2019_2026/dream_qumix_k4v4_decodecal_146_v1"
out="$PWD/out/aime2019_2026/dream_qumix_k4v4_decodecal_240_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo 'K4/V4 queue already running'; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD:$src${PYTHONPATH:+:$PYTHONPATH}"
cat >"$out/worker.py" <<'PY'
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import dream_qumix_decodecal_aime as old
import dream_qumix_decode_calibration as cal

src, out = map(Path, sys.argv[1:3])
previous = out.with_name("dream_qumix_k4v4_decodecal_146_v1")
wiki = src / f"wikitext_train_{cal.WIKI_REV}.parquet"
assert wiki.is_file()
src_hash = "8d4f21a86d85aeddfa9db15dcadbb3560d6779000492f1fbeef31dbc0ad22bc3"
def read(p):
    return json.loads(p.read_text())

# Use the archived generation path. Change the actual V quantizer call.
code = Path(old.full.__file__).read_text()
call = "qm.quantize_values(segment_v.float())"
assert code.count(call) == 1, "Unexpected archived value quantizer"
impl = out/"quant_runner_k4v4.py"
impl.write_text(code.replace(call,"qm.quantize_values(segment_v.float(), bits=4)"))
spec = importlib.util.spec_from_file_location("quant_runner_k4v4",impl)
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)
# Diagnostic reads do not participate in generation or NFE.
full.Observer.inspect = lambda *args: None
def suffix_period(text):
    n = len(text)
    best = period = 0
    for p in range(1,min(512,n//3)+1):
        if text[-p:] != text[-2*p:-p]:
            continue
        lo,hi = p,n-p
        while lo < hi:
            k = (lo+hi+1)//2
            if text[n-k:] == text[n-p-k:n-p]:
                lo = k
            else:
                hi = k-1
        if lo+p >= max(128,3*p) and lo+p > best:
            best,period = lo+p,p
    return best,period

def main():
    opts = dict(revision=old.probe.REV,trust_remote_code=True,local_files_only=True)
    tok = AutoTokenizer.from_pretrained(old.probe.MODEL,**opts)
    model = AutoModelForCausalLM.from_pretrained(old.probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    path = out/"calibration_k4v4.pt"
    config = dict(protocol=cal.PROTOCOL,revision=old.probe.REV,key_budget=4,value_bits=4)
    if not path.exists() and (previous/path.name).is_file():
        path.hardlink_to(previous/path.name)
    if not path.exists():
        corpus = cal.wikitext_train(src)
        obj = cal.fit(model,cal.segments(tok,corpus),budget=4.0)
        obj.update(config=config,dataset_fingerprint=corpus._fingerprint)
        tmp = path.with_suffix(".tmp")
        torch.save(obj,tmp)
        tmp.replace(path)
    obj = torch.load(path,map_location="cpu",weights_only=True)
    assert obj["config"] == config and len(obj["trace"]) == 64
    assert len(obj["params"]) == len(model.model.layers)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    params = [tuple(t.cuda() for t in layer) for layer in obj["params"]]
    print("K4/V4 calibration",digest,"mean K payload bits",torch.cat([p[2].flatten() for p in params]).float().mean().item(),flush=True)
    catalogue,prefix,suffix,after = old.catalogue()
    refs = out/"bf16"
    refs.mkdir(exist_ok=True)
    rows = []
    for task in catalogue:
        i, year, gold = task["id"],task["year"],task["gold"]
        prompt = prefix + task["problem"] + suffix
        ph = hashlib.sha256(prompt.encode()).hexdigest()
        name = f"item_{i}.json"
        refdir = src/"bf16" if (src/"bf16"/name).exists() else refs
        ref = old.baseline(model,tok,task,prompt,refdir)
        text = tok.decode(ref["token_ids"],skip_special_tokens=True)
        pred = full.answer(text,after)
        lowpath = src/f"qumix_{i}.json"
        low = read(lowpath) if lowpath.exists() else None
        if low:
            assert (low["id"],low["year"],low["revision"],low["after_think"],low["prompt_sha256"],low["calibration_sha256"]) == (i,year,old.probe.REV,after,ph,src_hash)
            assert (low["bf16_nfe"],low["bf16_tokens"],low["bf16_pred"]) == (ref["nfe"],ref["gen_tokens"],pred)
        dest = out/f"qumix_{i}.json"
        prior = previous/dest.name
        item = dest if dest.exists() else prior
        if item.exists():
            q = read(item)
        else:
            baseline = dict(id=i,prompt=prompt,gold=gold[0],pred=pred,tokens=ref["gen_tokens"],nfe=ref["nfe"])
            q = full.generate(model,tok,params,baseline,after,digest)
            q.update(year=year,accepted_answers=gold,config=config,
                     qumix_correct=int(q["qumix_pred"] in gold),bf16_correct=int(pred in gold),prompt_sha256=ph)
        assert (q["id"],q["year"],q["accepted_answers"],q["config"],q["calibration_sha256"],q["prompt_sha256"]) == (i,year,gold,config,digest,ph)
        assert (q["block"],q["threshold"],q["after_think"],q["bf16_pred"],q["bf16_nfe"],q["bf16_tokens"]) == (32,.9,after,pred,ref["nfe"],ref["gen_tokens"])
        assert q["qumix_tokens"] == len(q["token_ids"]) <= 16384
        if not dest.exists():
            full.save(dest,q)
        row = dict(id=i,year=year)
        for label,record in [("bf16",(text,int(pred in gold),ref["gen_tokens"],ref["nfe"],ref["eos"])),
                             ("k4v4",(q["text"],q["qumix_correct"],q["qumix_tokens"],q["qumix_nfe"],q["eos"])),
                             ("old",(low["text"],low["qumix_correct"],low["qumix_tokens"],low["qumix_nfe"],low["eos"]) if low else None)]:
            if record:
                txt,correct,n,nfe,eos = record
                sz,p = suffix_period(txt)
                values = (int(p>0),sz,p,len(txt)-sz+1 if p else None,correct,n,nfe,eos,int(n==16384))
            else:
                values = (None,)*9
            for key,val in zip(("loop","suffix_chars","period_chars","start_char","correct","tokens","nfe","eos","cap"),values):
                row[f"{label}_{key}"] = val
        rows.append(row)
        temp = out/"per_id.csv.tmp"
        with temp.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(out/"per_id.csv")
        print(f"{len(rows)}/240 ID={i}",flush=True)
    lines = []
    for label,group in [("all",rows),("holdout",[r for r in rows if r["year"]!=2024])]+[(str(y),[r for r in rows if r["year"]==y]) for y in range(2019,2027)]:
        for m in ("bf16","k4v4","old"):
            paired = [r for r in group if r[m+"_correct"] is not None]
            if not paired: continue
            def total(key): return sum(r[key] for r in paired)
            n = len(paired)
            lines.append(f"{label} {m} n={n} loops={total(m+'_loop')} correct={total(m+'_correct')} cap={total(m+'_cap')} mean_tokens={total(m+'_tokens')/n:.1f} mean_NFE={total(m+'_nfe')/n:.1f} NFE_per100={100*total(m+'_nfe')/total(m+'_tokens'):.2f} tax_NFE_pct={100*(total(m+'_nfe')/total('bf16_nfe')-1):+.2f}")
    common = [r for r in rows if r["old_loop"] is not None]
    for a,b in [(1,0),(0,1)]:
        lines.append(f"loops old={a} -> K4/V4={b}: {[r['id'] for r in common if (r['old_loop'],r['k4v4_loop'])==(a,b)]}")
    cases = [r for r in common if r["old_loop"] and r["bf16_correct"] and not r["old_correct"]]
    for loop in (0,1):
        for correct in (0,1):
            lines.append(f"old lost+loop -> K4/V4 loop={loop} correct={correct}: {[r['id'] for r in cases if (r['k4v4_loop'],r['k4v4_correct'])==(loop,correct)]}")
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print(*lines,sep="\n",flush=True)
with torch.inference_mode():
    main()
PY
"$py" -m py_compile "$out/worker.py"
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$src" "$out" "$previous" >"$log" 2>&1 <<'QUEUE' &
set -eu
py=$1; src=$2; out=$3
mkdir -p "$4"
exec 7>>"$4/queue.lock"
echo "Waiting for any previous K4/V4 worker"
flock 7
locks="$HOME/.cache/dream_aime/gpu_locks"
mkdir -p "$locks"
while :; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}; free=${free//[[:space:]]/}
    [[ $uuid == GPU-bbba09e7-ef87-452c-7d34-cb2a03510f2c ]] || continue
    [[ $free =~ ^[0-9]+$ ]] && ((free>=49152)) || continue
    exec 8>>"$locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()' </dev/null >/dev/null 2>&1; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "GPU=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/worker.py" "$src" "$out" >"$attempt" 2>&1 </dev/null; then tail -n 6 "$attempt"; exit 0; else rc=$?; fi
      tail -n 10 "$attempt"
      grep -Eiq 'CUDA out of memory|CUDA-capable device\(s\) is/are busy' "$attempt" || exit "$rc"
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for GPU 2 with 48 GiB"
  sleep 60
done
QUEUE
echo "K4/V4 PID=$! | $log"

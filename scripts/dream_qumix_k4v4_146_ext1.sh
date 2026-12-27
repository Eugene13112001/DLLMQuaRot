#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Run on ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
src="$PWD/out/aime2019_2026/dream_qumix_decodecal64x512_g128_b32_aime8_v2"
out="$PWD/out/aime2019_2026/dream_qumix_k4v4_decodecal_146_v1"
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
ids = [*range(60,90), *range(1825,1941)]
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
    rows = []
    for i in ids:
        low = read(src/f"qumix_{i}.json")
        ref = read(src/"bf16"/f"item_{i}.json")
        assert ref["id"] == low["id"] == i and ref["revision"] == low["revision"] == old.probe.REV
        assert ref["year"] == low["year"] and low["calibration_sha256"] == src_hash
        prompt = ref["prompt"]
        assert hashlib.sha256(prompt.encode()).hexdigest() == low["prompt_sha256"]
        text = tok.decode(ref["token_ids"],skip_special_tokens=True)
        after = low["after_think"]
        pred = full.answer(text,after)
        assert pred == low["bf16_pred"] and ref["nfe"] == low["bf16_nfe"]
        assert len(ref["token_ids"]) == ref["gen_tokens"] == low["bf16_tokens"]
        dest = out/f"qumix_{i}.json"
        if not dest.exists():
            baseline = dict(id=i,prompt=prompt,gold=low["accepted_answers"][0],pred=pred,
                            tokens=ref["gen_tokens"],nfe=ref["nfe"])
            q = full.generate(model,tok,params,baseline,after,digest)
            q.update(year=ref["year"],accepted_answers=low["accepted_answers"],config=config,
                     qumix_correct=int(q["qumix_pred"] in low["accepted_answers"]),
                     bf16_correct=low["bf16_correct"],prompt_sha256=low["prompt_sha256"])
            full.save(dest,q)
        q = read(dest)
        assert (q["id"],q["config"],q["calibration_sha256"],q["prompt_sha256"]) == (i,config,digest,low["prompt_sha256"])
        row = dict(id=i,year=ref["year"])
        for label,txt,correct,n,nfe in [
            ("bf16",text,low["bf16_correct"],ref["gen_tokens"],ref["nfe"]),
            ("old",low["text"],low["qumix_correct"],low["qumix_tokens"],low["qumix_nfe"]),
            ("k4v4",q["text"],q["qumix_correct"],q["qumix_tokens"],q["qumix_nfe"])]:
            s,p = suffix_period(txt)
            for key,val in dict(loop=int(p>0),suffix_chars=s,period_chars=p,correct=correct,tokens=n,nfe=nfe).items():
                row[f"{label}_{key}"] = val
        rows.append(row)
        temp = out/"per_id.csv.tmp"
        with temp.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(out/"per_id.csv")
        print(f"{len(rows)}/146 ID={i}",flush=True)
    def total(method,key):
        return sum(r[f"{method}_{key}"] for r in rows)
    lines = []
    for m in ("bf16","old","k4v4"):
        lines.append(f"{m}: loops={total(m,'loop')}/146 correct={total(m,'correct')}/146 "
                     f"mean_tokens={total(m,'tokens')/146:.1f} tax_NFE={100*(total(m,'nfe')/total('bf16','nfe')-1):+.2f}%")
    for a,b in [(1,0),(0,1)]:
        lines.append(f"loops old={a} -> K4/V4={b}: {[r['id'] for r in rows if (r['old_loop'],r['k4v4_loop'])==(a,b)]}")
    assert (total("bf16","loop"),total("old","loop")) == (8,59)
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print(*lines,sep="\n",flush=True)
with torch.inference_mode():
    main()
PY
"$py" -m py_compile "$out/worker.py"
for id in {60..89} {1825..1940}; do
  test -s "$src/bf16/item_$id.json" && test -s "$src/qumix_$id.json" || { echo "Missing pair $id"; exit 1; }
done
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$src" "$out" >"$log" 2>&1 <<'QUEUE' &
set -eu
py=$1; src=$2; out=$3
locks="$HOME/.cache/dream_aime/gpu_locks"
mkdir -p "$locks"
while :; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}; free=${free//[[:space:]]/}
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
  echo "$(date -Is) Waiting for 48 GiB"
  sleep 60
done
QUEUE
echo "K4/V4 PID=$! | $log"

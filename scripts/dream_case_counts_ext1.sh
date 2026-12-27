(
set -e
(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Run on evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
out="$base/dream_count_cases_quant_bcbb33ed609b"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Already active: $out"; exit 0; }
test -x "$py"
for f in dream_kvq4_trace_dreamreasoner_aime90_v1/policy.json dream_qumix_k4v4_decodecal_240_v1/quant_runner_k4v4.py dream_qumix_k4v4_decodecal_240_v1/calibration_k4v4.pt; do test -s "$base/$f" || { echo "Missing $base/$f"; exit 1; }; done
tmp=$(mktemp "$out/.payload.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
base64 -d >"$tmp" <<'PROBE_PAYLOAD'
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
PROBE_PAYLOAD
echo "bcbb33ed609bfb25f5660418584739552cc53615b033d35f026d1302987396fc  $tmp" | sha256sum -c -
tar -xzf "$tmp" -C "$out" probe.py cases.json
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1${PYTHONPATH:+:$PYTHONPATH}"
"$py" -m py_compile "$out/probe.py"
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -eu
py=$1
out=$2
locks="$HOME/.cache/dream_aime/gpu_locks"
mkdir -p "$locks"
while :; do
  while IFS=, read -r uuid free mode; do
    uuid=${uuid//[[:space:]]/}; free=${free//[[:space:]]/}; mode=${mode//[[:space:]]/}
    [[ "$mode" == Default && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    exec 8>>"$locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()'; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "$(date -Is) GPU=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/probe.py" "$out" >"$attempt" 2>&1 </dev/null; then
        echo "Finished | $out"; exit 0
      else
        rc=$?
        tail -n 10 "$attempt"
        grep -Eiq 'out of memory|CUDA-capable device.*busy' "$attempt" || exit "$rc"
      fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for Default GPU with 64 GiB"
  sleep 60
done
QUEUE
echo "PID=$! | log=$log | results=$out"
)
(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Run on evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
out="$base/dream_count_cases_bf16_66f82d5d8b17"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Already active: $out"; exit 0; }
test -x "$py"
for f in dream_kvq4_trace_dreamreasoner_aime90_v1/policy.json dream_qumix_k4v4_decodecal_240_v1/quant_runner_k4v4.py dream_qumix_k4v4_decodecal_240_v1/calibration_k4v4.pt; do test -s "$base/$f" || { echo "Missing $base/$f"; exit 1; }; done
tmp=$(mktemp "$out/.payload.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
base64 -d >"$tmp" <<'PROBE_PAYLOAD'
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
Ptfn+lyf63N9rs/1uT7/N5//AekINb8AeAAA
PROBE_PAYLOAD
echo "66f82d5d8b1746f60a18edb0c6940f16301d3880ed9696a64112479270f4d1ee  $tmp" | sha256sum -c -
tar -xzf "$tmp" -C "$out" probe.py cases.json
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1${PYTHONPATH:+:$PYTHONPATH}"
"$py" -m py_compile "$out/probe.py"
python3 - "$out/cases.json" "$base/dream_kvq4_trace_dreamreasoner_aime90_v1" <<'CHECK'
import hashlib,json,sys
from pathlib import Path
cases=json.loads(Path(sys.argv[1]).read_text())
for c in cases:
    ids=json.loads((Path(sys.argv[2])/("bf16_%s.json"%c["id"])).read_text())["token_ids"]
    assert hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()==c["token_sha"]
print("BF16 archives OK:",len(cases),"comparisons")
CHECK
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -eu
py=$1
out=$2
locks="$HOME/.cache/dream_aime/gpu_locks"
mkdir -p "$locks"
while :; do
  while IFS=, read -r uuid free mode; do
    uuid=${uuid//[[:space:]]/}; free=${free//[[:space:]]/}; mode=${mode//[[:space:]]/}
    [[ "$mode" == Default && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    exec 8>>"$locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()'; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "$(date -Is) GPU=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/probe.py" "$out" >"$attempt" 2>&1 </dev/null; then
        echo "Finished | $out"; exit 0
      else
        rc=$?
        tail -n 10 "$attempt"
        grep -Eiq 'out of memory|CUDA-capable device.*busy' "$attempt" || exit "$rc"
      fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for Default GPU with 64 GiB"
  sleep 60
done
QUEUE
echo "PID=$! | log=$log | results=$out"
)
)

(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
test -s "$att/probe.py"
test -x "$py"
mkdir -p "$HOME/.cache/dream_aime/gpu_locks"
df -hP "$base"
uptime -s
helper=$(mktemp "$base/resume_rank_full_XXXXXX")
cat >"$helper" <<'QUEUE'
set -euo pipefail
py=$1
out=$2
att=$3
worker=$4
trap 'rc=$?; echo "$(date -Is) exit=$rc"' EXIT
trap 'echo "SIGTERM"; exit 143' TERM
trap 'echo "SIGINT"; exit 130' INT
echo "$(date -Is) PID=$$ worker=$worker"
CUDA_VISIBLE_DEVICES="" "$py" "$worker" "$out" "$att" check
while :; do
  if (( $(df -Pk "$out" | awk 'END{print $4}') < 2097152 )); then echo "$(date -Is) Waiting for 2 GiB disk"; sleep 60; continue; fi
  while IFS=, read -r idx uuid free mode; do
    idx=${idx//[[:space:]]/}
    [[ $idx =~ ^[0-3]$ ]] || continue
    uuid=${uuid//[[:space:]]/}
    free=${free//[[:space:]]/}
    mode=${mode//[[:space:]]/}
    [[ ( "$mode" == Default || "$mode" == Exclusive_Process ) && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    if [[ "$mode" == Exclusive_Process ]]; then
      apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || continue
      [[ -z "$apps" ]] || continue
    fi
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=64*2**30'; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "$(date -Is) GPU=$idx UUID=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$worker" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
        cat "$out/summary.txt"
        exit 0
      else
        rc=$?
        echo "$(date -Is) worker exit=$rc"
        tail -n 15 "$attempt"
        grep -Eiq 'CUDA out of memory|CUDA-capable device.*busy' "$attempt" || exit "$rc"
      fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k3,3nr)
  echo "$(date -Is) Waiting for GPU 0/1/2/3 with 64 GiB"
  sleep 60
done
QUEUE
bash -n "$helper"
for arm in full rank; do
  out="$base/dream_aime90_full_order_k4v4_v1"
  if [[ $arm == rank ]]; then out="$base/dream_aime90_bf_rank_k4v4_v1"; fi
  worker="$out/$arm.py"
  [[ -s "$worker" ]] || { echo "Missing $worker"; continue; }
  [[ ! -f "$out/FINISHED" ]] || { echo "$arm finished"; continue; }
  exec 9>>"$out/queue.lock"
  flock -n 9 || { echo "$arm already active"; exec 9>&-; continue; }
  log=$(mktemp "$out/queue_resume_XXXXXX.log")
  nohup bash "$helper" "$py" "$out" "$att" "$worker" </dev/null >"$log" 2>&1 &
  pid=$!
  exec 9>&-
  echo "$arm PID=$pid | $log"
done
sleep 5
for d in "$base/dream_aime90_full_order_k4v4_v1" "$base/dream_aime90_bf_rank_k4v4_v1"; do
  last=$(ls -t "$d"/queue_resume_*.log 2>/dev/null | head -1 || true)
  if [[ -n $last ]]; then echo "$last"; tail -n 6 "$last"; fi
done
)

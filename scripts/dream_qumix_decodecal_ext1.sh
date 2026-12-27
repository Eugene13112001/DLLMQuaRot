(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Use evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
old=out/aime2019_2026/dream_qumix_b32_t09_g16384_holdout7_v1
out=out/aime2019_2026/dream_qumix_decodecal64x512_g128_b32_aime8_v2
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo 'Corrected QuMix queue already running'; exit 0; }
test -x "$py"
for file in manifest.json quant_runner.py run.py reports.py; do test -s "$old/$file"; done
python3 - "$out" <<'INSTALL'
import base64,gzip,hashlib,sys
from pathlib import Path
dest=Path(sys.argv[1])
data=gzip.decompress(base64.b64decode('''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'''))
assert hashlib.sha256(data).hexdigest()=='24f77ab47a5e6fab8d5aa0c4077aba31ccfb92eb976892094a49112eb0493679'
p=dest/'dream_qumix_decode_calibration.py'
if p.exists() and p.read_bytes()!=data and hashlib.sha256(p.read_bytes()).hexdigest()!='3b1aee64c779775025ad0ad43e113754bbce798b0cb9c979a2ea6202d23a5f64': raise SystemExit(f'Existing source differs: {p}')
tmp=p.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(p)
data=gzip.decompress(base64.b64decode('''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'''))
assert hashlib.sha256(data).hexdigest()=='8fa93bc96371943c087e6c1acf343148ad14754fa1cbdc368d62bbbe4527ef36'
p=dest/'dream_qumix_decodecal_aime.py'
if p.exists() and p.read_bytes()!=data: raise SystemExit(f'Existing source differs: {p}')
tmp=p.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(p)
INSTALL
export PYTHONPATH="$PWD:$PWD/$out${PYTHONPATH:+:$PYTHONPATH}"
"$py" "$out/dream_qumix_decodecal_aime.py" --check
export HF_DATASETS_CACHE="$HOME/.cache/dream_aime/datasets"
mkdir -p "$HF_DATASETS_CACHE" "$HOME/.cache/dream_aime/dataset_hub"
if [[ ! -s "$out/decode_calibration.pt" ]]; then
  HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$py" -c 'from dream_qumix_decode_calibration import wikitext_train; import sys; print("WikiText train rows:",len(wikitext_train(sys.argv[1])))' "$out"
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$py" -c 'from dream_qumix_decode_calibration import wikitext_train; import sys; print("Offline rows:",len(wikitext_train(sys.argv[1])))' "$out" 
fi
# Stop only our old QuMix wrapper and workers holding its lock or matching its exact runner.
python3 - "$old" <<'STOP'
import os, signal, sys, time
from pathlib import Path
old=Path(sys.argv[1]).resolve()
lock=old/"queue.lock"
root=Path.cwd()
def targets():
    result=[]
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid!=os.getuid() or (p/"cwd").resolve()!=root: continue
            args=(p/"cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
            cmd=Path(args[0]).name
            if str(old.relative_to(root)) not in args and str(old) not in args: continue
            wrapper=cmd=="bash" and args[1:3]==["-s","--"] and (p/"fd/9").resolve()==lock
            worker=cmd.startswith("python") and any(Path(a).resolve()==old/"worker.py" for a in args[1:] if a.endswith("/worker.py"))
            if wrapper or worker: result.append(int(p.name))
        except (OSError,ValueError): pass
    return result
for pid in targets():
    try: os.kill(pid,signal.SIGTERM); print("Stopping old QuMix PID",pid,flush=True)
    except ProcessLookupError: pass
for _ in range(60):
    if not targets(): break
    time.sleep(1)
else: sys.exit("Old QuMix still terminating; rerun the command.")
STOP
# A previous queue's sleep can inherit FD 9 for at most a polling interval.
exec 7>>"$old/queue.lock"
flock -w 80 7 || { echo 'Previous queue lock still held'; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
log=$(mktemp "$out/queue_$(date -u +%Y%m%d_%H%M%S)_XXXX.log")
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -eu
py=$1; d=$2
mkdir -p "$HOME/.cache/dream_aime/gpu_locks"
while :; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}; free=${free//[[:space:]]/}
    [[ $free =~ ^[0-9]+$ ]] && ((free>=49152)) || continue
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=47*2**30' </dev/null >/dev/null 2>&1; then
      attempt=$(mktemp "$d/attempt_XXXXXX.log")
      echo "GPU=$uuid"
      echo "Worker log: $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$d/dream_qumix_decodecal_aime.py" "$d" >"$attempt" 2>&1 </dev/null; then echo 'Completed 240/240'; exit 0; else rc=$?; fi
      tail -n 12 "$attempt"
      if ! grep -Eq 'OutOfMemoryError: CUDA out of memory|CUDA-capable device\(s\) is/are busy or unavailable' "$attempt"; then exit "$rc"; fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for GPU (48 GiB)"
  sleep 60
done
QUEUE
echo "Corrected QuMix PID=$! log=$log"
)

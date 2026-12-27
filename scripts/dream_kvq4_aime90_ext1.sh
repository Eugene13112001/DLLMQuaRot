(
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Run on ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
orig="$base/dream_star_kvq_paper_v2_9e7d697bfa96"
out="$base/dream_kvq4_trace_dreamreasoner_aime90_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Already queued: $out"; exit 0; }
test -s "$orig/kvq/calibration_data.json"
export PYTHONPATH="$out/src:$orig/python_deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$py" - "$orig" "$out" <<'PY'
import hashlib, importlib, sys
from pathlib import Path
orig, out = map(Path, sys.argv[1:])
src = orig / "src/blockkv"
dst = out / "src/blockkv"
dst.mkdir(parents=True, exist_ok=True)
def persist(p, data):
    if p.exists() and p.read_bytes() != data:
        raise ValueError(f"Incompatible existing file: {p}")
    if not p.exists():
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
patches = {
    "dream_dllm_kvq": [("(hi - lo) / 3","(hi - lo) / 15"),(".clamp(0, 3)",".clamp(0, 15)")],
    "dream_kvq_trace_full": [("2+14*n/GROUP","4+12*n/GROUP"),("(bits-2)","(bits-4)"),("v_bits=2","v_bits=4")],
    "dream_dllm_kvq_aime": [("native-prefix-trace-2bit-v1","native-prefix-trace-4bit-v1")],
    "dream_dllm_kvq_archive": [
        ("if 2019 <= r[\"year\"] <= 2026","if 2024 <= r[\"year\"] <= 2026"),
        ("range(2019,2027)","range(2024,2027)"),("!= 240:","!= 90:"),
        ("Expected 240 distinct IDs","Expected 90 distinct IDs"),("}/240, year=","}/90, year="),
        ('method="trace-mixed-full-v2"','method="trace-mixed-full-k4v4-v1", key_base_bits=4, value_bits=4')]
}
for f in src.glob("*.py"):
    code = f.read_text(encoding="utf-8")
    for before, after in patches.get(f.stem, []):
        if code.count(before) != 1:
            raise ValueError(f"Unexpected source {f}: {before}")
        code = code.replace(before, after)
    compile(code, str(f), "exec")
    persist(dst/f.name, code.encode())
assert all((dst/(name+".py")).is_file() for name in patches)
data = (orig/"kvq/calibration_data.json").read_bytes()
persist(out/"calibration_data.json", data)
bootstrap = """import runpy, sys
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/"src"), str(root.parent/"dream_star_kvq_paper_v2_9e7d697bfa96"/"python_deps")]
import blockkv
if Path(blockkv.__file__).resolve().parent != root/"src/blockkv":
    raise RuntimeError(f"Unexpected blockkv: {blockkv.__file__}")
runpy.run_module("blockkv.dream_dllm_kvq_archive", run_name="__main__", alter_sys=True)
"""
persist(out/"launch_kvq4.py", bootstrap.encode())
sys.path[:0] = [str(dst.parent.resolve()), str((orig/"python_deps").resolve())]
importlib.invalidate_caches()
import torch, scipy.optimize
from blockkv import dream_dllm_kvq as kv
from blockkv import dream_dllm_kvq_archive, dream_kvq_trace_full
assert Path(kv.__file__).resolve().parent == dst.resolve()
x = torch.arange(16, dtype=torch.float32).repeat(2)
v = x.reshape(1,1,1,32)
k = x.reshape(1,1,32,1)
assert torch.equal(kv.values(v), v) and torch.equal(kv.keys(k,None,("error",0)), k)
print("K4/V4 CPU check passed; corpus SHA256:", hashlib.sha256(data).hexdigest())
PY
log=$(mktemp "$out/queue_$(date -u +%Y%m%d_%H%M%S)_XXXX.log")
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
locks="$HOME/.cache/dream_aime/gpu_locks"
mkdir -p "$locks"
while :; do
  while read -r free gpu; do
    (( free >= 65536 )) || continue
    exec 8>>"$locks/$gpu.lock"
    flock -n 8 || continue
    export CUDA_VISIBLE_DEVICES="$gpu"
    if "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported()' >/dev/null 2>&1; then
      echo "GPU=$gpu | DreamReasoner TRACE K4/V4"
      "$py" -u "$out/launch_kvq4.py" "$out" --paper --pilot-only
      "$py" - "$out" <<'CHECK'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
policy = json.loads((p/"policy.json").read_text())
assert policy["v_bits"] == 4 and len(policy["traces"]) == 8
assert policy["k_bits"] and all(4 <= x <= 4.9 for x in policy["k_bits"])
print("Pilot verified; effective K payload bits/layer:", policy["k_bits"], flush=True)
CHECK
      exec "$py" -u "$out/launch_kvq4.py" "$out" --paper
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=memory.free,uuid --format=csv,noheader,nounits | tr -d ',' | sort -nr)
  date -u '+%F %T UTC | waiting for accessible GPU with 64 GiB'
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

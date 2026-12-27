#!/usr/bin/env bash
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
  logdir="$HOME/quantization/dream_ppu_logs"
  mkdir -p "$logdir"
  exec 9>>"$logdir/submit.lock"
  flock 9
  jobs=$(squeue -u "$(id -un)" -h -o '%j')
  if grep -Fxq dream-b32-ppu-pilot <<<"$jobs"; then
    echo "Pilot already queued"
    exit 0
  fi
  exec sbatch --parsable -p labs-pool --gres=gpu:pool:1 --comment=ppu=whole \
    --time=01:00:00 --cpus-per-task=2 --job-name=dream-b32-ppu-pilot \
    --output="$logdir/%x-%j.log" "$0"
fi
img="${REGISTRY:?}/asllm:1.10.3-pytorch2.10.0-ubuntu24.04-sail2.1.0-cuda13.0-sglang0.5.12-vllm0.20.1-py312"
shopt -s nullglob
devices=()
for dev in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_sep /dev/alixpu_ppu* /dev/alixpu-caps/* /dev/alixpu-caps-imex-channels/*; do
  [[ -c "$dev" ]] && devices+=(--device "$dev")
done
(( ${#devices[@]} > 0 )) || { echo "No allocated PPU device nodes"; exit 1; }
mounts=(-v "$HOME:$HOME")
[[ ! -d /bmcp_lvm_fs ]] || mounts+=(-v /bmcp_lvm_fs:/bmcp_lvm_fs:ro)
podman image exists "$img" || podman pull "$img"
podman run --rm -i --ipc host --network host "${devices[@]}" "${mounts[@]}" \
  -e HOME="$HOME" -e CUDA_VISIBLE_DEVICES -e HF_TOKEN -e HF_ENDPOINT -e HF_HOME -w "$HOME" "$img" python3 -u - <<'PY'
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "Dream-org/DreamReasoner-8B"
opts = dict(revision="ed62b1d2c82ccd234b05ed2463b4c0ee640f2068", trust_remote_code=True)
print("torch", torch.__version__, "transformers", transformers.__version__, flush=True)
assert torch.cuda.device_count() == 1, f"Expected one visible PPU, got {torch.cuda.device_count()}"
print(torch.cuda.get_device_name(0), flush=True)
tok = AutoTokenizer.from_pretrained(model_id, **opts)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **opts).to("cuda").eval()
prompt = tok.apply_chat_template([dict(role="user",content="Compute 18 + 24.")],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
with torch.inference_mode():
    seq = model.block_diffusion_generate(input_ids=ids, max_new_tokens=64, block_length=32,
        temperature=0., confidence_threshold=.9, use_kv_cache=True, return_dict_in_generate=True)
torch.cuda.synchronize()
assert seq.sequences.shape[1] > ids.shape[1] and int(seq.nfe) > 0
print("DREAM_BF16_PPU_OK", "NFE", seq.nfe, "generated slots", seq.sequences.shape[1]-ids.shape[1])
PY

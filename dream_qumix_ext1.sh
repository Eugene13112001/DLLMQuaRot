(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]]
cd "$HOME/quantization/DLLMQuaRot"
out=out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1
mkdir -p "$out"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
for id in {60..89}; do
  test -s "out/aime2024/dreamreasoner8b_b32_bf16_t09_g16384_thinking/item_${id}.json"
done
runner=$(mktemp "$out/runner_XXXXXXXX.py")
cat >"$runner" <<'DREAM_PILOT_SOURCE'
"""Paired diagnostic on native DreamReasoner BF16 decoding. Run from the repo root."""
import copy
import importlib
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from blockkv.dream_tom import MODEL, REV, save
from third_party.qumix.qumix import reference as qm

OUT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")
SRC = Path("out/aime2024/dreamreasoner8b_b32_bf16_t09_g16384_thinking")
BASE = Path("out/aime2024/sdar8b_b32_bf16_t09_g16384")
# Reference QuMix allocation. This pilot uses its standard 1.5-bit key budget.
BUDGET = 1.5


def calibrate(model, tok):
    path = OUT / "calibration.pt"
    if path.exists():
        return torch.load(path, map_location="cuda", weights_only=True)
    layers = model.model.layers
    stats = [None] * len(layers)
    queries = {}

    def collect(layer, key):
        def hook(module, args, output):
            tensor = output[0].transpose(0, 1).float()
            if key:
                stats[layer] = qm.accumulate_stats(stats[layer], queries.pop(layer), tensor)
            else:
                queries[layer] = tensor
        return hook

    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = []
    for row in corpus:
        ids.extend(tok.encode(row["text"] + "\n", add_special_tokens=False))
        if len(ids) >= 8192:
            break
    if len(ids) < 8192:
        raise ValueError("Incomplete WikiText calibration corpus")
    handles = []
    for i, layer in enumerate(layers):
        for key, module in ((False, layer.self_attn.q_norm), (True, layer.self_attn.k_norm)):
            handles.append(module.register_forward_hook(collect(i, key)))
    positions = torch.arange(256, device="cuda")[None]
    allowed = positions[:, :, None] // 32 >= positions[:, None, :] // 32
    try:
        for start in range(0, 8192, 256):
            model(torch.tensor([ids[start:start+256]], device="cuda"),
                  position_ids=positions, attention_mask=allowed[:, None], use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    params = []
    for stat in stats:
        w, inv, spectrum = qm.build_basis(stat["Q"], stat["K"], stat["ntok"])
        params.append((w, inv, qm.allocate_bits(spectrum, BUDGET)))
    temp = path.with_suffix(".tmp")
    torch.save(params, temp)
    temp.replace(path)
    return params


def eligible_offset(position, length):
    return 0 <= position < length and (position < 2048 or 6144 <= position < 8192)


def run(model, tok, params, idx):
    path = OUT / f"item_{idx}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["id"] != idx or saved.get("matches_reference") is not True:
            raise ValueError(f"Unexpected saved result: {path}")
        if all(eligible_offset(row["offset"], saved["gen_tokens"]) for row in saved["probes"]):
            return
    ref = json.loads((SRC / f"item_{idx}.json").read_text())
    prompt = ref.get("prompt")
    if not prompt:
        old = json.loads((BASE / f"item_{idx}.json").read_text())
        user = old["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        prompt = tok.apply_chat_template([dict(role="user", content=user)], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    n = ids.shape[1]
    mask = model.config.mask_token_id
    pre = [[] for _ in params]
    states, rows, sampled = [], [], []
    original = model.forward
    storing = False

    def capture(i):
        def hook(module, args, output):
            if storing:
                pre[i].append(output.transpose(1, 2).contiguous())
        return hook

    def inspect(block, kw, offset):
        # Up to one early-revealed position per sampled block, checked again
        # after at least half a block of additional positions are visible.
        final = block[0]
        fill = [int(s.ne(mask).sum()) for s in states]
        fill.append(32)
        snapshots = states + [block]
        for e in range(1, len(states)):
            if fill[e] > 8:
                break
            late = next((j for j in range(e+1, len(fill)) if fill[j]-fill[e] >= 16), None)
            fresh = (states[e-1][0] == mask) & (states[e][0] != mask)
            for candidate in fresh.nonzero().flatten().tolist():
                if not eligible_offset(offset + candidate, ref["gen_tokens"]):
                    fresh[candidate] = False
            if late is None or not fresh.any():
                continue
            pos = int(fresh.nonzero()[0].item())
            token = int(final[pos])
            cache = copy.deepcopy(kw["past_key_values"])
            for i, layer in enumerate(cache.layers):
                key = torch.cat(pre[i], 2)
                assert key.shape == layer.keys.shape and key.shape[2] % 32 == 0
                w, inv, bits = params[i]
                kq = qm.quantize_keys(key.float(), w, inv, bits).to(key.dtype)
                cos, sin = model.model.rotary_emb(kq, torch.arange(key.shape[2], device=key.device)[None])
                rotary = importlib.import_module(type(model).__module__).apply_rotary_pos_emb
                _, layer.keys = rotary(kq, kq, cos, sin)
                layer.values = qm.quantize_values(layer.values.float()).to(key.dtype)
            row = dict(offset=offset+pos, token=token, early_fill=fill[e], late_fill=fill[late])
            for stage, s in (("early", snapshots[e]), ("late", snapshots[late])):
                hidden = s.clone()
                hidden[0, pos] = mask
                for name, c in (("bf16", kw["past_key_values"]), ("qumix", cache)):
                    logits = original(hidden, **dict(kw, past_key_values=c, store_kv=False)).logits
                    p = logits[0, pos].float().softmax(-1)
                    row[stage+"_"+name] = dict(top=int(p.argmax()), p=float(p[token]))
            if any(not (0 <= row[key]["p"] <= 1) for key in
                   ("early_bf16", "early_qumix", "late_bf16", "late_qumix")):
                raise ValueError(f"Invalid probability on AIME {idx} at {offset+pos}")
            rows.append(row)
            break

    def observed(block, **kw):
        nonlocal storing
        offset = int(kw["position_ids"][0, 0]) - n
        selected = (0 <= offset < 2048 or 6144 <= offset < 8192) and (offset // 32) % 4 == 0
        if selected and not kw["store_kv"]:
            states.append(block.clone())
        if states and kw["store_kv"]:
            sampled.append(offset)
            inspect(block, kw, offset)
            states.clear()
        storing = kw["store_kv"]
        try:
            return original(block, **kw)
        finally:
            storing = False

    handles = [layer.self_attn.k_norm.register_forward_hook(capture(i))
               for i, layer in enumerate(model.model.layers)]
    model.forward = observed
    try:
        result = model.block_diffusion_generate(input_ids=ids, max_new_tokens=16384,
            block_length=32, temperature=0., confidence_threshold=.9, use_kv_cache=True,
            return_dict_in_generate=True)
    finally:
        model.forward = original
        for h in handles:
            h.remove()
    gen = result.sequences[0,n:].tolist()
    stops = model.config.eos_token_id
    stops = set(stops if isinstance(stops,list) else [stops]) | {tok.eos_token_id}
    gen = gen[:next((i for i,t in enumerate(gen) if t in stops),len(gen))]
    text = tok.decode(gen, skip_special_tokens=True)
    matches = gen == ref["token_ids"] if "token_ids" in ref else text.strip() == ref.get("text","").strip()
    dst = path if matches else OUT / f"replay_mismatch_{idx}.json"
    save(dst, dict(id=idx, revision=REV, prompt=prompt, block=32, threshold=.9,
                   key_budget=BUDGET, value_bits=2, calibration="wikitext train first 8192 tokens",
                   gen_tokens=len(gen), token_ids=gen, text=text, matches_reference=matches,
                   sampled_blocks=sampled, probes=rows))
    print(idx, "reference match",matches,"positions",len(rows),dst,flush=True)
    if not matches:
        raise ValueError("BF16 replay differs from saved reference; diagnostic saved separately")


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    opts = dict(revision=REV, trust_remote_code=True, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, **opts).cuda().eval()
    params = calibrate(model, tok)
    for idx in range(60, 90):
        run(model, tok, params, idx)


if __name__ == "__main__":
    main()

DREAM_PILOT_SOURCE
log="$out/queue_$(date -u +%Y%m%d_%H%M%S).log"
nohup bash -s -- "$py" "$out" "$runner" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
exec 9>>"$out/run.lock"
exec 8>>"$out/full_queue.lock"
flock -n 8 || { echo 'РџРѕР»РЅР°СЏ РѕС‡РµСЂРµРґСЊ СѓР¶Рµ Р·Р°РїСѓС‰РµРЅР°'; exit 0; }
echo 'РћР¶РёРґР°СЋ Р·Р°РІРµСЂС€РµРЅРёСЏ РїСЂРµРґС‹РґСѓС‰РµРіРѕ Р·Р°РїСѓСЃРєР°, РµСЃР»Рё РѕРЅ Р°РєС‚РёРІРµРЅ'
flock 9
while true; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}
    if (( free >= 40960 )) && CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1, device="cuda"); assert torch.cuda.is_bf16_supported()'; then
      export CUDA_VISIBLE_DEVICES="$uuid"
      echo "$(date -Is) GPU $uuid"
      export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
      exec "$py" -u "$3"
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Р–РґСѓ 40 Р“РёР‘"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

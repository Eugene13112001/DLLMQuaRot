(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]]
cd "$HOME/quantization/DLLMQuaRot"
out=out/aime2024/dreamreasoner8b_b32_qumix_t09_g16384_full_v1
test -s out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1/calibration.pt
mkdir -p "$out"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
for id in {60..89}; do
  test -s "out/aime2024/dreamreasoner8b_b32_bf16_t09_g16384_thinking/item_${id}.json"
done
runner=$(mktemp "$out/runner_XXXXXXXX.py")
cat >"$runner" <<'FULL_SOURCE'
"""AIME 2024 DreamReasoner full QuMix trajectory and paired diagnostic reads."""
import copy
import csv
import hashlib
import importlib
import json
import math
import re
from random import Random
from pathlib import Path
from statistics import fmean

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from blockkv.dream_tom import MODEL, REV, save
from third_party.qumix.qumix import reference as qm

ROOT = Path("out/aime2024")
SRC = ROOT / "dreamreasoner8b_b32_bf16_t09_g16384_thinking"
PILOT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")
OUT = ROOT / "dreamreasoner8b_b32_qumix_t09_g16384_full_v1"
IDS = range(60, 90)
BOX = re.compile(r"\\boxed\s*\{\s*(\d{1,3})\s*\}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def answer(text, after):
    if after and "</think>" not in text:
        return None
    boxes = BOX.findall(text.rsplit("</think>", 1)[-1] if after else text)
    return int(boxes[-1]) if boxes else None


def baseline(i):
    ref = read(SRC / f"item_{i}.json")
    replay = read(PILOT / f"item_{i}.json")
    if replay["id"] != i or not replay["matches_reference"] or replay["revision"] != REV:
        raise ValueError(f"Invalid BF16 replay {i}")
    budget = ref.get("budgets", {}).get("16384", {})
    pred = ref.get("pred", budget.get("pred"))
    if "pred" not in ref and "pred" not in budget:
        raise ValueError(f"Missing BF16 prediction {i}: {list(ref)}")
    return dict(id=i, prompt=replay["prompt"], text=replay["text"],
                gold=int(ref["gold"]), pred=None if pred is None else int(pred),
                tokens=int(ref["gen_tokens"]), nfe=int(ref["nfe"]))


def selected(offset):
    return (0 <= offset < 2048 or 6144 <= offset < 8192) and offset//32 % 4 == 0


class Observer:
    def __init__(self, model, params, prompt_len, stops):
        self.model, self.params, self.prompt_len = model, params, prompt_len
        self.original = model.forward
        self.rotary = importlib.import_module(type(model).__module__).apply_rotary_pos_emb
        self.stops = stops
        self.raw = [[] for _ in params]
        self.anchors = [None for _ in params]
        self.current = {}
        self.states, self.probes, self.blocks = [], [], []
        self.calls = self.probe_calls = self.steps = 0
        self.storing = False

    def capture(self, layer):
        def hook(module, args, out):
            if self.storing:
                self.current[layer] = out.transpose(1, 2).contiguous()
        return hook

    def seal(self, cache, start, width):
        # Quantize newly committed groups with the pilot's first-256-token
        # scale grids. While the anchor is growing, refresh its earlier groups.
        assert width % 32 == start % 32 == 0
        for i, layer in enumerate(cache.layers):
            k = self.current.pop(i)
            v = layer.values[:, :, start:].clone()
            exact = layer.keys[:, :, start:].clone()
            assert v.shape == k.shape == exact.shape and k.shape[2] == width
            self.raw[i].append((exact, v))
            old = self.anchors[i]
            if old is None:
                segment_k, segment_v = k, v
            else:
                segment_k = torch.cat((old[0], k), 2)
                segment_v = torch.cat((old[1], v), 2)
            if start < 256:
                self.anchors[i] = (segment_k[:, :, :256].clone(), segment_v[:, :, :256].clone())
            w, inv, bits = self.params[i]
            qk = qm.quantize_keys(segment_k.float(), w, inv, bits).to(k.dtype)
            qv = qm.quantize_values(segment_v.float()).to(v.dtype)
            lo = 0 if start < 256 else start
            size = start+width-lo
            qk = qk[:, :, -size:]
            cos, sin = self.model.model.rotary_emb(qk, torch.arange(lo,start+width,device=k.device)[None])
            _, rotated = self.rotary(qk, qk, cos, sin)
            layer.keys[:, :, lo:] = rotated
            layer.values[:, :, lo:] = qv[:, :, -size:]

    def exact_cache(self, cache):
        shadow = copy.copy(cache)
        shadow.layers = []
        for layer, chunks in zip(cache.layers, self.raw):
            duplicate = copy.copy(layer)
            duplicate.keys = torch.cat([x[0] for x in chunks], 2)
            duplicate.values = torch.cat([x[1] for x in chunks], 2)
            shadow.layers.append(duplicate)
        return shadow

    def inspect(self, final, kw, offset):
        mid = self.model.config.mask_token_id
        states = self.states + [final]
        fill = [int(s.ne(mid).sum()) for s in states]
        limit = next((j for j,t in enumerate(final[0].tolist()) if t in self.stops),32)
        for e in range(1,len(states)):
            if fill[e] > 8:
                break
            late = next((j for j in range(e+1,len(states)) if fill[j]-fill[e]>=16),None)
            fresh = (states[e-1][0,:limit]==mid) & (states[e][0,:limit]!=mid)
            candidates = [p for p in fresh.nonzero().flatten().tolist()
                          if (offset+p)//2048 == offset//2048]
            if late is None or not candidates:
                continue
            pos = candidates[0]
            token = int(final[0,pos])
            cache = kw["past_key_values"]
            shadow = self.exact_cache(cache)
            row = dict(offset=offset+pos, token=token, early_fill=fill[e], late_fill=fill[late])
            for stage,state in (("early",states[e]),("late",states[late])):
                hidden = state.clone()
                hidden[0,pos] = mid
                for arm,c in (("bf16",shadow),("qumix",cache)):
                    logits = self.original(hidden, **dict(kw,store_kv=False,past_key_values=c)).logits
                    prob = logits[0,pos].float().softmax(-1)
                    value = float(prob[token])
                    if not math.isfinite(value):
                        raise ValueError("Nonfinite diagnostic probability")
                    row[f"{stage}_{arm}"] = dict(top=int(prob.argmax()),p=value)
                    self.probe_calls += 1
            self.probes.append(row)
            break

    def __call__(self, block, **kw):
        start = int(kw["position_ids"][0,0])
        offset = start-self.prompt_len
        store = kw["store_kv"]
        self.calls += 1
        if not store:
            self.steps += 1
            if selected(offset):
                self.states.append(block.clone())
        elif self.states:
            self.inspect(block, kw, offset)
            self.states.clear()
        self.storing = store
        try:
            result = self.original(block, **kw)
        finally:
            self.storing = False
        if store:
            self.seal(kw["past_key_values"],start,block.shape[1])
            self.blocks.append(dict(offset=offset,denoise_steps=self.steps,width=block.shape[1]))
            self.steps = 0
        return result


def generate(model,tok,params,b,after,digest):
    ids = tok(b["prompt"],add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    n = ids.shape[1]
    eos = model.config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
    obs = Observer(model,params,n,stops)
    handles = [layer.self_attn.k_norm.register_forward_hook(obs.capture(i))
               for i,layer in enumerate(model.model.layers)]
    model.forward = obs
    try:
        result = model.block_diffusion_generate(input_ids=ids,max_new_tokens=16384,block_length=32,
            confidence_threshold=.9,temperature=0.,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        model.forward = obs.original
        for h in handles:
            h.remove()
    assert int(result.nfe)==obs.calls and not obs.steps
    gen = result.sequences[0,n:].tolist()
    end = next((j for j,t in enumerate(gen) if t in stops),len(gen))
    text = tok.decode(gen[:end],skip_special_tokens=True)
    pred = answer(text,after)
    return dict(id=b["id"], gold=b["gold"], bf16_pred=b["pred"], qumix_pred=pred,
                bf16_tokens=b["tokens"],qumix_tokens=end,bf16_nfe=b["nfe"],qumix_nfe=obs.calls,
                delta_nfe=obs.calls-b["nfe"],bf16_correct=int(b["gold"]==b["pred"]),
                qumix_correct=int(pred==b["gold"]), diagnostic_calls=obs.probe_calls,
                eos=end<len(gen),token_ids=gen[:end],text=text,blocks=obs.blocks,probes=obs.probes,
                revision=REV,calibration_sha256=digest,after_think=after,block=32,threshold=.9)


def table(name,rows):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base = [baseline(i) for i in IDS]
    # Match every saved prediction including missing and wrong answers.
    choices = [after for after in (False,True) if all(answer(b["text"],after)==b["pred"] for b in base)]
    if not choices or sum(b["pred"]==b["gold"] for b in base)!=19:
        raise ValueError("Saved BF16 scorer does not reproduce all 30 predictions and 19 correct")
    after = choices[0]
    path = PILOT/"calibration.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    opts = dict(revision=REV,trust_remote_code=True,local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL,**opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    params = torch.load(path,map_location="cuda",weights_only=True)
    assert len(params)==len(model.model.layers)
    rows,diagnostics = [],[]
    for b in base:
        i = b["id"]
        item = OUT/f"item_{i}.json"
        if not item.exists():
            print("Starting",i,flush=True)
            save(item,generate(model,tok,params,b,after,digest))
        r = read(item)
        assert (r["id"],r["revision"],r["calibration_sha256"],r["after_think"])==(i,REV,digest,after)
        rows.append({k:r[k] for k in ("id","gold","bf16_pred","qumix_pred","bf16_correct",
                    "qumix_correct","bf16_tokens","qumix_tokens","bf16_nfe","qumix_nfe","delta_nfe","diagnostic_calls")})
        for trajectory, obj in (("bf16",read(PILOT/f"item_{i}.json")),("qumix",r)):
            for stage in ("early","late"):
                for lo,hi in ((0,2048),(6144,8192)):
                    probes = [p for p in obj["probes"] if lo<=p["offset"]<min(hi,obj["gen_tokens"] if trajectory=="bf16" else r["qumix_tokens"])]
                    pairs = [(p[stage+"_bf16"],p[stage+"_qumix"],p["token"]) for p in probes]
                    kept = [(a["p"],c["p"]) for a,c,t in pairs if a["top"]==c["top"]==t]
                    diagnostics.append(dict(id=i,trajectory=trajectory,stage=stage,start=lo,end=hi,
                        n=len(pairs),changed=sum(a["top"]!=c["top"] for a,c,t in pairs),
                        both=len(kept),mean_loss_pp=fmean(100*(a-c) for a,c in kept) if kept else None,
                        at_risk=sum(a>=.9 for a,c in kept),down=sum(a>=.9>c for a,c in kept)))
        table("per_id.csv",rows)
        table("remask_per_id.csv",diagnostics)
        print(rows[-1],flush=True)
    totals = dict(n=len(rows),bf16_correct=sum(x["bf16_correct"] for x in rows),
        qumix_correct=sum(x["qumix_correct"] for x in rows),mean_delta_nfe=fmean(x["delta_nfe"] for x in rows),
        tax_pct=100*sum(x["delta_nfe"] for x in rows)/sum(x["bf16_nfe"] for x in rows),
        lost=[x["id"] for x in rows if x["bf16_correct"]>x["qumix_correct"]],
        gained=[x["id"] for x in rows if x["bf16_correct"]<x["qumix_correct"]])
    rng = Random(20261129)
    boot = {"delta_accuracy_pp": [], "mean_delta_nfe": [], "tax_pct": []}
    for _ in range(10000):
        sample = rng.choices(rows, k=len(rows))
        boot["delta_accuracy_pp"].append(100*fmean(x["qumix_correct"]-x["bf16_correct"] for x in sample))
        boot["mean_delta_nfe"].append(fmean(x["delta_nfe"] for x in sample))
        boot["tax_pct"].append(100*sum(x["delta_nfe"] for x in sample)/sum(x["bf16_nfe"] for x in sample))
    totals["paired_bootstrap_95"] = {key:[sorted(v)[249],sorted(v)[9749]] for key,v in boot.items()}
    save(OUT/"summary.json",totals)
    print(totals,flush=True)


if __name__=="__main__":
    main()

FULL_SOURCE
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

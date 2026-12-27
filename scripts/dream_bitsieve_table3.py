"""DreamReasoner port of the published Fast-dLLM BitSieve runtime, batch size one."""
import argparse
import csv
import hashlib
import json
import re
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
from types import MethodType
from unittest.mock import patch


MODEL = "Dream-org/DreamReasoner-8B"
REV = "ed62b1d2c82ccd234b05ed2463b4c0ee640f2068"
MODES = ("dense", "mage", "bitsieve")
TARGET = {"dense": 163, "mage": 142, "bitsieve": 140}
ARCHIVE = Path("out/aime2019_2026/dream_kvq4_trace_dreamreasoner_aime90_v1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def gate(counts, n):
    return n == 200 and all(counts[m] == TARGET[m] for m in MODES)


def aime_data():
    rows = []
    for i in [*range(60, 90), *range(2005, 2065)]:
        meta = read(ARCHIVE / f"bf16_{i}.json")["meta"]
        year = 2024 if i < 90 else 2025 if i < 2035 else 2026
        if (meta["id"], meta["year"]) != (i, year) or not meta["prompt"] or not meta["gold"]:
            raise ValueError(f"Invalid AIME record {i}")
        rows.append(dict(id=i, year=year, prompt=meta["prompt"], gold=meta["gold"],
                         after_think=meta["after_think"]))
    return rows


def sparse_forward(session):
    def forward(layer, hidden_states, position_embeddings, **kwargs):
        shape = (*hidden_states.shape[:2], -1, layer.head_dim)
        q = layer.q_norm(layer.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = layer.k_norm(layer.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = layer.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = layer.rotary_fn(q, k, *position_embeddings)
        y = session.attend(layer.layer_idx, q, k, v)
        session.stage_if_committing(layer.layer_idx, k, v)
        y = y.transpose(1, 2).reshape(*hidden_states.shape[:2], -1).contiguous()
        return layer.o_proj(y), None
    return forward


def generate(model, tok, prompt, mode, cap, threshold):
    import torch
    from transformers import DynamicCache
    from bitsieve_fastdllm.cache import PackedKVCache
    from bitsieve_fastdllm.config import ExperimentConfig
    from bitsieve_fastdllm.runtime.generation_utils import sample_logits, select_unmask
    from bitsieve_fastdllm.runtime.session import BitSieveSession

    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    n = ids.shape[1]
    stop = model.config.eos_token_id
    stops = set(stop if isinstance(stop, list) else [stop]) | {tok.eos_token_id}
    mask = model.config.mask_token_id
    width = 32
    end = ((n + cap + width - 1) // width) * width
    if end > model.config.max_position_embeddings:
        raise ValueError(f"Sequence exceeds context: {end}")
    native = DynamicCache(config=model.config)
    pre = n // width * width
    calls = 0
    if pre:
        ix = torch.arange(pre, device=model.device)
        attn = (ix[:, None] // width >= ix[None, :] // width)[None]
        model.model(input_ids=ids[:, :pre], position_ids=ix[None], attention_mask=attn,
                    past_key_values=native, use_cache=True, store_kv=True)
        calls += 1
    session = None
    layers = model.model.layers
    if mode != "dense":
        cfg = ExperimentConfig()
        cfg.selector.mode, cfg.selector.topk = "all", 128
        cfg.quant.k_bits = cfg.quant.v_bits = 16 if mode == "mage" else 4
        cfg.quant.residual_tokens = 0 if mode == "mage" else 32
        cfg.quant.param_dtype = "bfloat16"
        cfg.backend, cfg.max_cache_tokens = "triton", end
        cfg.generation.threshold, cfg.generation.max_new_tokens = threshold, cap
        # DEQUANT compact buffer, as in the released quality configuration.
        cfg.compact_format = "bf16"
        kv_heads = model.config.num_key_value_heads
        hd = layers[0].self_attn.head_dim
        cache = PackedKVCache(num_layers=len(layers), batch_size=1, num_kv_heads=kv_heads,
                              head_dim=hd, max_tokens=end, quant=cfg.quant, device=model.device,
                              compute_dtype=torch.bfloat16, backend=cfg.backend)
        if pre:
            cache.begin_append(pre)
            for idx, layer in enumerate(native.layers):
                cache.stage_layer(idx, layer.keys, layer.values)
            cache.commit_append()
        native = None
        session = BitSieveSession(cache, cfg, num_q_heads=model.config.num_attention_heads,
                                  num_kv_heads=kv_heads, head_dim=hd, compute_dtype=torch.bfloat16)
    tokens, blocks = [], []
    eos = False
    with ExitStack() as stack:
        if session:
            forward = sparse_forward(session)
            for layer in layers:
                a = layer.self_attn
                stack.enter_context(patch.object(a, "forward", MethodType(forward, a)))
        for offset in range(pre, end, width):
            block = ids.new_full((1, width), mask)
            known = max(0, n-offset)
            if known:
                block[:, :known] = ids[:, offset:n]
            ix = torch.arange(offset, offset+width, device=model.device)
            attn = torch.ones((1, width, offset+width), dtype=torch.bool, device=model.device)
            args = dict(position_ids=ix[None], cache_position=ix, attention_mask=attn,
                        past_key_values=native, use_cache=native is not None)
            if session:
                session.begin_block(list(range(known, width)))
            steps = 0
            for start in range(0, width, 8):
                small = block[:, start:start+8]
                while (masked := small.eq(mask)).any():
                    if session:
                        session.prepare_forward(steps)
                    logits = model(input_ids=block, store_kv=False, **args).logits[:, start:start+8]
                    if session and steps == 0:
                        session.finish_step0()
                    prediction, confidence = sample_logits(logits, temperature=0., top_p=1.)
                    take = select_unmask(confidence, masked, schedule="threshold", threshold=threshold,
                                         fixed_steps_per_block=0, step_index=steps)
                    if prediction[take].eq(mask).any():
                        raise RuntimeError("Decoder selected MASK as a committed token")
                    small[take] = prediction[take]
                    steps += 1
            if session:
                session.prepare_forward(steps, commit_current=True)
                cache.begin_append(width)
            model.model(input_ids=block, store_kv=True, **args)
            if session:
                cache.commit_append()
                session.end_block()
            blocks.append(steps)
            calls += steps + 1
            new = block[0, known:].tolist()[:cap-len(tokens)]
            cut = next((j for j, t in enumerate(new) if t in stops), len(new))
            tokens.extend(new[:cut])
            if cut < len(new):
                eos = True
                break
    return dict(token_ids=tokens, length=len(tokens), text=tok.decode(tokens, skip_special_tokens=True),
                nfe=calls, denoise_steps_by_block=blocks, eos=eos)


def run_stage(root, stage, rows, model, tok, protocol):
    from bitsieve_fastdllm.eval.metrics import score_prediction
    dest = root / stage
    dest.mkdir(exist_ok=True)
    summaries = []
    math = stage == "math200"
    cap, threshold = (2048, .95) if math else (16384, .9)
    for idx, row in enumerate(rows):
        prompt = tok.apply_chat_template([dict(role="user", content=row["problem"])], tokenize=False,
                        add_generation_prompt=True, enable_thinking=True) if math else row["prompt"]
        ident = row["id"]
        signature = hashlib.sha256(json.dumps([protocol, row, prompt, cap, threshold],
                    sort_keys=True).encode()).hexdigest()
        for mode in MODES:
            path = dest / f"{idx:03}_{mode}.json"
            if path.exists():
                r = read(path)
                if (r["id"], r["mode"], r["signature"]) != (ident, mode, signature):
                    raise ValueError(f"Result provenance mismatch: {path}")
            else:
                r = generate(model, tok, prompt, mode, cap, threshold)
                if math:
                    score = int(score_prediction("math500", r["text"], [row["answer"]]))
                else:
                    text = r["text"]
                    if row["after_think"]:
                        text = text.rsplit("</think>", 1)[1] if "</think>" in text else ""
                    boxes = re.findall(r"\\boxed\s*\{\s*(\d{1,3})\s*\}", text)
                    score = int(bool(boxes) and int(boxes[-1]) in row["gold"])
                r.update(id=ident, mode=mode, correct=score, signature=signature, prompt=prompt)
                save(path, r)
            summaries.append({k:r[k] for k in ("id","mode","correct","length","nfe","eos")})
        print(stage, idx+1, "/", len(rows), ident, flush=True)
    with (dest/"per_id.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    metrics = {}
    for mode in MODES:
        group = [r for r in summaries if r["mode"] == mode]
        total = sum(r["nfe"] for r in group)
        metrics[mode] = dict(n=len(group), correct=sum(r["correct"] for r in group),
                             mean_tokens=mean(r["length"] for r in group),
                             median_tokens=median(r["length"] for r in group), total_nfe=total,
                             tax_pct=100*(total/metrics["dense"]["total_nfe"]-1) if metrics else 0.)
    save(dest/"summary.json", metrics)
    print(json.dumps(metrics), flush=True)
    return {m:metrics[m]["correct"] for m in MODES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--check-gate", nargs=3, type=int, metavar=("DENSE","MAGE","BITSIEVE"))
    args = parser.parse_args()
    if args.check_gate:
        return 0 if gate(dict(zip(MODES, args.check_gate)), 200) else 2
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    root = args.root.resolve()
    rows = read(root/"bundle/math200.json")
    aime = aime_data()
    if len(rows) != 200 or len({r["id"] for r in rows}) != 200:
        raise ValueError("Invalid MATH manifest")
    opts = dict(revision=REV, trust_remote_code=True, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, **opts).cuda().eval()
    protocol = (root/"bundle.sha256").read_text().strip()
    with torch.inference_mode():
        counts = run_stage(root, "math200", rows, model, tok, protocol)
        passed = gate(counts, len(rows))
        save(root/"gate.json", dict(passed=passed, observed=counts, expected=TARGET))
        if not passed:
            print("Table 3 gate closed; see gate.json", flush=True)
            return 2
        run_stage(root, "aime90", aime, model, tok, protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

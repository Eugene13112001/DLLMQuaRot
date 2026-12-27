"""Paired DreamReasoner/KIVI on the local 90-question AIME manifest."""
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from blockkv.dream_dllm_kvq_aime import answer, read, run_item
from blockkv.dream_dllm_kvq_archive import block_report, record_blocks, report
from blockkv.dream_kivi_official import OfficialCache, SETTINGS
from blockkv.dream_tom import MODEL, REV, save


def suffix_period(text):
    best = period = 0
    n = len(text)
    for p in range(1, min(512, n//3)+1):
        if text[-p:] != text[-2*p:-p]:
            continue
        lo, hi = p, n-p
        while lo < hi:
            k = (lo+hi+1)//2
            if text[n-k:] == text[n-p-k:n-p]:
                lo = k
            else:
                hi = k-1
        if lo+p >= max(128, 3*p) and lo+p > best:
            best, period = lo+p, p
    return best, period


@torch.inference_mode()
def main(bits, root):
    manifest = Path(__file__).with_name("dream_kivi_aime90.json")
    rows = sorted((r for r in read(manifest)["rows"] if 2024 <= r["year"] <= 2026),
                  key=lambda r: (r["year"], r["id"]))
    assert Counter(r["year"] for r in rows) == {2024:30, 2025:30, 2026:30}
    assert [r["id"] for r in rows] == [*range(60,90), *range(2005,2065)]
    assert rows[0]["gold"] == [204] and "Aya" in rows[0]["problem"]
    model_path = Path.home()/".cache/huggingface/hub/models--Dream-org--DreamReasoner-8B/snapshots"/REV
    opts = dict(local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_path, **opts)
    assert torch.cuda.device_count() == 1, "Expected one Slurm-visible PPU"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, **opts).cuda().eval()
    cache = OfficialCache(bits)
    config = dict(SETTINGS, bits=bits, model=MODEL, revision=REV, block=32,
                  threshold=.9, cap=16384, temperature=0, thinking=True,
                  scorer="last_boxed_integer_full_text", device=torch.cuda.get_device_name(0))
    print("READY", config, flush=True)
    aggregate, totals = [], {}
    for r in rows:
        idx = r["id"]
        user = r["problem"] + "\n" + r"Solve the problem and put your final integer answer in \boxed{}."
        prompt = tok.apply_chat_template([dict(role="user",content=user)], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        assert prompt.endswith("<|im_start|>assistant\n<think>\n")
        meta = dict(id=idx, year=r["year"], gold=r["gold"], prompt=prompt, config=config)
        pair = dict(id=idx, year=r["year"])
        for arm, mode in (("bf16","archive_bf16"), ("kivi","archive_kvq")):
            dest = root/f"{arm}_{idx}.json"
            print("Processing", idx, arm, flush=True)
            if dest.exists():
                item = read(dest)
                assert item["meta"] == meta and item["arm"] == arm, dest
            else:
                item = run_item(model, tok, None, {"prompt":prompt}, mode, cache_transform=cache,
                                scoring_per_block=0, quant_label="kivi")
                if idx == 60 and (not cache.audited or not item["probes"]):
                    raise RuntimeError(f"Pilot verification incomplete for {arm}")
                pred = answer(item["text"], False)
                length, period = suffix_period(item["text"])
                item.update(meta=meta, arm=arm, pred=pred, correct=int(pred in r["gold"]),
                            suffix_chars=length, period_chars=period,
                            start_char=len(item["text"])-length+1 if length else None)
                save(dest,item)
            assert len(item["token_ids"]) == item["gen_tokens"] and item["nfe"] > 0
            record_blocks(totals,item,"kivi")
            for key in ("correct","pred","nfe","eos","diagnostic_calls","mirror_calls","start_char"):
                pair[f"{arm}_{key}"] = item[key]
            pair.update({arm+"_tokens":item["gen_tokens"], arm+"_generation_calls":item["nfe"],
                         arm+"_loop":int(bool(item["suffix_chars"])), arm+"_cap":int(item["gen_tokens"]==16384)})
        pair["delta_nfe"] = pair["kivi_nfe"]-pair["bf16_nfe"]
        aggregate.append(pair)
        report(root,aggregate,"kivi")
        block_report(root,totals)
        print(f"Verified {len(aggregate)}/90 ID={idx} delta_NFE={pair['delta_nfe']}",flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))

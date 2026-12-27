"""Paired native DreamReasoner trajectories and per-block cache interventions."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import torch
from blockkv.dream_dllm_kvq_aime import CONFIG, PILOT, PRIOR, answer, calibrate, read, run_item
from blockkv.dream_tom import MODEL, REV, save

ARCH = Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1")
HOLD = Path("out/aime2019_2026/dream_qumix_b32_t09_g16384_holdout7_v1")
OLD = Path("out/aime2024/dream_dllm_kvq2_v1")


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(root, rows, quant='kvq'):
    write_csv(root / "per_question.csv", rows)
    groups = {"all": rows, "holdout": [r for r in rows if r["year"] != 2024]}
    groups.update({year: [r for r in rows if r["year"] == year] for year in range(2019, 2027)})
    summary = []
    for name, group in groups.items():
        if not group:
            continue
        s = {"group": name, "n": len(group)}
        for arm in ("bf16", quant):
            for key in ("correct", "tokens", "nfe", "generation_calls"):
                field = f"{arm}_{key}"
                s[field] = sum(r[field] for r in group)
            s[arm+"_accuracy_pct"] = 100*s[arm+"_correct"]/len(group)
            s[arm+"_mean_tokens"] = s[arm+"_tokens"]/len(group)
        for key in ("nfe", "generation_calls"):
            s["tax_"+key+"_pct"] = 100*(s[quant+"_"+key]/s["bf16_"+key]-1)
        summary.append(s)
    write_csv(root / "summary.csv", summary)


def record_blocks(totals, item, quant='kvq'):
    probes = {(p["block_start"],p["stage"]):p for p in item["probes"]}
    split = "pilot2024" if item["meta"]["year"]==2024 else "holdout"
    for index, block in enumerate(item["blocks"]):
        for stage in ("early","late"):
            c = totals.setdefault((split,item["arm"],index,stage),Counter())
            c["reached"] += 1
            p = probes.get((block["start"],stage))
            if p is None:
                continue
            c["probed"] += 1
            c["top_disagreement"] += p["bf16_top"]!=p[quant+"_top"]
            if p["bf16_top"]!=p["token"]:
                continue
            c["bf16_restored"] += 1
            if p[quant+"_top"]!=p["token"]:
                c["changed"] += 1
                continue
            c["both_restored"] += 1
            c["loss_sum_pp"] += 100*(p["bf16_p"]-p[quant+"_p"])
            if p["bf16_p"]>=.9:
                c["at_threshold"] += 1
                c["fell_below"] += p[quant+"_p"]<.9


def block_report(root, totals):
    rows = []
    for (split,arm,index,stage), c in sorted(totals.items()):
        row = dict(split=split,trajectory=arm,block_index=index,stage=stage)
        for key in ("reached","probed","top_disagreement","bf16_restored","changed","both_restored","at_threshold","fell_below"):
            row[key] = c[key]
        for name,num,den,factor in (("changed_pct","changed","bf16_restored",100),
                                     ("down_pct","fell_below","at_threshold",100),
                                     ("loss_pp","loss_sum_pp","both_restored",1)):
            row[name] = factor*c[num]/c[den] if c[den] else None
        rows.append(row)
    if rows:
        write_csv(root/"remask_by_block.csv", rows)


@torch.inference_mode()
def main(root, paper=False, pilot_only=False, kivi=False):
    quant = "kivi" if kivi else "kvq"
    options = {}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    manifest = next(p for p in (HOLD/"manifest.json", ARCH/"manifest.json") if p.is_file())
    rows = [r for r in read(manifest)["rows"] if 2019 <= r["year"] <= 2026]
    if Counter(r["year"] for r in rows) != {y:30 for y in range(2019,2027)} or len({r["id"] for r in rows}) != 240:
        raise ValueError("Expected 240 distinct IDs, 30 per year")
    pilot = next(r for r in rows if r["id"] == 60 and r["year"] == 2024)
    prefix, suffix = read(PILOT/"item_60.json")["prompt"].split(pilot["problem"])
    after, = {read(PRIOR/f"item_{i}.json")["after_think"] for i in range(60,90)}
    opts = dict(revision=REV, local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, **opts).cuda().eval()
    if kivi:
        if kivi == 'official':
            from blockkv.dream_kivi_official import OfficialCache, SETTINGS
            cache_view = OfficialCache()
        else:
            from blockkv.dream_kivi import cache_view, SETTINGS
        config = dict(CONFIG, **SETTINGS)
        artifact = {"policy": None}
        import json
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        options = dict(cache_transform=cache_view, scoring_per_block=0, quant_label=quant)
    else:
        path = root/"policy.json"
        config = dict(CONFIG, method="trace-mixed-full-v2") if paper else CONFIG
        if not path.exists():
            if paper:
                from blockkv.dream_kvq_trace_full import calibrate as fit_full
                datafile=root/"calibration_data.json"
                artifact=dict(config=config, source_sha256=hashlib.sha256(datafile.read_bytes()).hexdigest(),
                              **fit_full(model,tok,read(datafile)["data"]))
            elif (OLD/"policy.json").is_file():
                artifact = read(OLD/"policy.json")
            else:
                from datasets import load_dataset
                examples = load_dataset("openai/gsm8k","main",split="train[:16]")
                artifact = dict(config=CONFIG, calibration_split="openai/gsm8k main train[:16]", **calibrate(model,tok,examples))
            if artifact["config"] != config:
                raise ValueError("Incompatible prior calibration")
            save(path,artifact)
        artifact = read(path)
        if artifact["config"] != config or paper and artifact["source_sha256"] != hashlib.sha256((root/"calibration_data.json").read_bytes()).hexdigest():
            raise ValueError("Incompatible calibration")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metrics = []
    totals = {}
    pilot_id = 60 if paper or kivi else 62
    for r in sorted(rows,key=lambda r:(r["id"] != pilot_id,r["year"],r["id"])):
        if pilot_only and r["id"]!=pilot_id:
            break
        i, year = r["id"], r["year"]
        prompt = prefix+r["problem"]+suffix
        meta = dict(id=i, year=year, prompt=prompt, gold=r["gold"], config=config, policy_hash=digest, after_think=after)
        stats = dict(year=year,id=i)
        for arm in ("bf16",quant):
            dest = root/f"{arm}_{i}.json"
            if dest.exists():
                item = read(dest)
                if item["meta"] != meta or item["arm"] != arm:
                    raise ValueError(f"Incompatible saved result {dest}")
            else:
                print("Starting",year,i,arm,flush=True)
                item = run_item(model,tok,artifact["policy"],{"prompt":prompt},("archive_bf16" if arm=="bf16" else "archive_kvq"), **options)
                pred = answer(item["text"],after)
                if arm == "bf16":
                    ref = PILOT/f"item_{i}.json" if year==2024 else ARCH/str(year)/"bf16"/f"item_{i}.json"
                    if ref.exists():
                        old = read(ref)
                        nfe = old.get("nfe")
                        if year == 2024:
                            prior = read(PRIOR/f"item_{i}.json")
                            nfe = prior["bf16_nfe"]
                            if prior["bf16_pred"] != pred:
                                raise ValueError(f"Scorer mismatch ID {i}")
                        if (old["prompt"],old["revision"],old["token_ids"],nfe) != (prompt,REV,item["token_ids"],item["nfe"]):
                            raise ValueError(f"BF16 replay mismatch ID {i}")
                if i == pilot_id and not item["probes"]:
                    raise ValueError(f"No probes on pilot ID {i}, arm {arm}")
                item.update(meta=meta,arm=arm,pred=pred,correct=int(pred in r["gold"]))
                save(dest,item)
            record_blocks(totals,item,quant)
            stats.update({arm+"_correct":item["correct"],arm+"_tokens":item["gen_tokens"],
                          arm+"_nfe":item["nfe"],arm+"_pred":item["pred"],arm+"_eos":item["eos"],
                          arm+"_generation_calls":item["nfe"]+(item["scoring_calls"] if arm==quant else 0),
                          arm+"_diagnostic_calls":item["diagnostic_calls"],arm+"_mirror_calls":item["mirror_calls"],
                          arm+"_paired_blocks":len(item["probes"])//2,arm+"_blocks":len(item["blocks"])})
        for key in ("correct","tokens","nfe","generation_calls"):
            stats["delta_"+key] = stats[quant+"_"+key]-stats["bf16_"+key]
        metrics.append(stats)
        report(root,metrics,quant)
        block_report(root,totals)
        print(f"Verified {len(metrics)}/240, year={year}, ID={i}, delta NFE={stats['delta_nfe']}",flush=True)


if __name__=="__main__":
    try:
        main(Path(sys.argv[1]), "--paper" in sys.argv[2:], "--pilot-only" in sys.argv[2:])
    except torch.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        sys.exit(75)

"""AIME 2019–2026, paired native trajectories, same-state remasking in every block."""
import argparse
import copy
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from blockkv.dream_star_quant import calibrate

MODEL = "Dream-org/DreamReasoner-8B"
REV = "ed62b1d2c82ccd234b05ed2463b4c0ee640f2068"
OLD = Path("out/aime2024")
PILOT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")
ARCH = Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1")
HOLD = Path("out/aime2019_2026/dream_qumix_b32_t09_g16384_holdout7_v1")
BOX = re.compile(r"\\boxed\s*\{\s*(\d{1,3})\s*\}")


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def atomic(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def prediction(text, after):
    if after and "</think>" not in text:
        return None
    boxes = BOX.findall(text.rsplit("</think>",1)[-1] if after else text)
    return int(boxes[-1]) if boxes else None


def check_cache(cache):
    count = 0
    for layer in cache.layers:
        for t in (layer.keys, layer.values):
            if t is not None and t.numel():
                if t.dtype != torch.bfloat16:
                    raise ValueError(f"Unexpected KV-cache dtype {t.dtype}")
                count += 1
    return count


@torch.inference_mode()
def trajectory(active, peer, tok, prompt, arm):
    ids = tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(active.device)
    n = ids.shape[1]
    mask = active.config.mask_token_id
    eos = active.config.eos_token_id
    stops = set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
    native = active.forward
    other = peer.forward
    peer_arm = "star" if arm=="bf16" else "bf16"
    shadow = None
    states, blocks = [], {}
    last = None
    calls = diagnostic = mirrors = cache_checks = 0

    def inspect(final, start, kw):
        nonlocal diagnostic
        if final.shape[1] != 32 or start+32 <= 0:
            return
        entry = blocks.setdefault(start,dict(start=start, status="no_eligible_pair"))
        snapshots = states + [final]
        fill = [int(x.ne(mask).sum()) for x in snapshots]
        for e in range(1,len(states)):
            if fill[e]>8:
                break
            later = next((j for j in range(e+1,len(fill)) if fill[j]-fill[e]>=16),None)
            if later is None:
                continue
            fresh = (states[e-1][0]==mask) & (states[e][0]!=mask)
            for pos in fresh.nonzero().flatten().tolist():
                if start+pos < 0 or any(t in stops for t in final[0,max(0,-start):pos+1].tolist()):
                    continue
                target = int(final[0,pos])
                entry.update(status="paired",position=start+pos,token=target)
                for stage,j in (("early",e),("late",later)):
                    hidden = snapshots[j].clone()
                    hidden[0,pos] = mask
                    entry[stage+"_fill"] = fill[j]
                    for tag,fn,cache in ((arm,native,kw["past_key_values"]),(peer_arm,other,shadow)):
                        logits = fn(hidden,**dict(kw,store_kv=False,past_key_values=cache)).logits
                        p = logits[0,pos].float().softmax(-1)
                        prob = float(p[target])
                        if not math.isfinite(prob):
                            raise ValueError("Nonfinite diagnostic")
                        entry[stage+"_"+tag] = dict(top=int(p.argmax()),p=prob)
                        diagnostic += 1
                return

    def observe(block, **kw):
        nonlocal shadow, last, calls, mirrors, cache_checks
        start = int(kw["position_ids"][0,0])-n
        cache = kw["past_key_values"]
        if shadow is None:
            shadow = copy.deepcopy(cache)
        if not kw["store_kv"]:
            if block.shape[1]==32 and start+32>0:
                if last and last[0]!=start:
                    raise ValueError("Unexpected unsealed block")
                last = (start,kw)
                states.append(block.clone())
        else:
            if states:
                if last[0]!=start:
                    raise ValueError("Unexpected block alignment")
                inspect(block,start,kw)
            states.clear()
            last = None
            other(block,**dict(kw,past_key_values=shadow))
            mirrors += 1
        calls += 1
        result = native(block,**kw)
        if kw["store_kv"]:
            a,b = check_cache(cache),check_cache(shadow)
            if a!=b or a==0:
                raise ValueError("Unmatched prefix caches")
            cache_checks += 1
        return result

    active.forward = observe
    try:
        seq = active.block_diffusion_generate(input_ids=ids,block_length=32,max_new_tokens=16384,
            temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        active.forward = native
    all_ids = seq.sequences[0,n:].tolist()
    length = next((j for j,t in enumerate(all_ids) if t in stops),len(all_ids))
    if last:
        start, kw = last
        final = states[-1].clone()
        visible = seq.sequences[:,n+start:n+start+32]
        final[:,:visible.shape[1]] = visible
        inspect(final,start,kw)
    if int(seq.nfe)!=calls or not cache_checks:
        raise ValueError(f"Failed NFE/cache audit {seq.nfe=} {calls=} {cache_checks=}")
    records=[]
    for start in range(-(n%32),length,32):
        rec=blocks.get(start,dict(start=start,status="no_snapshot"))
        if rec.get("position",-1)>=length:
            rec=dict(start=start,status="outside_answer")
        records.append(rec)
    tokens=all_ids[:length]
    return dict(tokens=tokens,text=tok.decode(tokens,skip_special_tokens=True),eos=length<len(all_ids),
                nfe=calls,diagnostic_calls=diagnostic,mirror_calls=mirrors,cache_checks=cache_checks,blocks=records)


def table(path, rows):
    if not rows:
        return
    tmp=path.with_suffix(".tmp")
    with tmp.open("w", newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def reports(root, items):
    rows=[]
    groups={}
    for item in items:
        a,b=item["bf16"],item["star"]
        rows.append(dict(year=item["year"],id=item["id"],bf16_correct=a["correct"],star_correct=b["correct"],
                         bf16_pred=a["pred"],star_pred=b["pred"],bf16_nfe=a["nfe"],star_nfe=b["nfe"],
                         delta_nfe=b["nfe"]-a["nfe"],tax_pct=100*(b["nfe"]/a["nfe"]-1),
                         bf16_tokens=len(a["tokens"]),star_tokens=len(b["tokens"])))
        for arm,result in (("bf16",a),("star",b)):
            for j,rec in enumerate(result["blocks"],1):
                for stage in ("early","late"):
                    g=groups.setdefault((arm,j,stage),[0,0,0,0,0,0,0,0.])
                    g[0]+=1
                    if rec["status"]!="paired":
                        continue
                    x,y=rec[stage+"_bf16"],rec[stage+"_star"]
                    restored=x["top"]==rec["token"]
                    both=restored and y["top"]==rec["token"]
                    g[1]+=1
                    g[2]+=int(restored)
                    g[3]+=int(restored and not both)
                    g[4]+=int(both)
                    g[5]+=int(both and x["p"]>=.9)
                    g[6]+=int(both and x["p"]>=.9>y["p"])
                    if both:
                        g[7]+=100*(x["p"]-y["p"])
    table(root/"per_id.csv",rows)
    summary=[]
    for group in ["ALL","holdout"]+sorted({r["year"] for r in rows}):
        sel=[r for r in rows if group=="ALL" or group==r["year"] or group=="holdout" and r["year"]!=2024]
        if sel:
            totals={k:sum(r[k] for r in sel) for k in ("bf16_correct","star_correct","bf16_nfe","star_nfe","bf16_tokens","star_tokens")}
            summary.append(dict(group=group,n=len(sel),**totals,
                bf16_acc_pct=100*totals["bf16_correct"]/len(sel),star_acc_pct=100*totals["star_correct"]/len(sel),
                tax_pct=100*(totals["star_nfe"]/totals["bf16_nfe"]-1)))
    table(root/"summary.csv",summary)
    table(root/"by_block.csv",[dict(trajectory=k[0],block=k[1],stage=k[2],reached=n,paired=p,
              restored=r,changed=c,change_pct=100*c/r if r else None,both=b,at_risk=a,down=d,
              down_pct=100*d/a if a else None,mean_loss_pp=s/b if b else None)
              for k,(n,p,r,c,b,a,d,s) in sorted(groups.items())])


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--dense-paper",action="store_true")
    parser.add_argument("--pilot-only",action="store_true")
    args=parser.parse_args()
    root=args.out
    manifest=next((p for p in (HOLD/"manifest.json",ARCH/"manifest.json") if p.exists()),None)
    if manifest is None:
        raise FileNotFoundError("Missing previous AIME manifest")
    rows=[r for r in read(manifest)["rows"] if 2019<=r["year"]<=2026]
    if len({r["id"] for r in rows})!=240 or any(sum(r["year"]==y for r in rows)!=30 for y in range(2019,2027)):
        raise ValueError("Expected 240 distinct AIME items")
    rows.sort(key=lambda r:(r["id"]!=60,r["year"],r["id"]))
    if (rows[0]["year"],rows[0]["id"])!=(2024,60):
        raise ValueError("Pilot ID mismatch")
    p60=read(PILOT/"item_60.json")["prompt"]
    prefix,suffix=p60.split(rows[0]["problem"])
    saved=OLD/"dreamreasoner8b_b32_qumix_t09_g16384_full_v1"
    after_values={read(saved/f"item_{i}.json")["after_think"] for i in range(60,90)}
    if len(after_values)!=1:
        raise ValueError("Scorer mismatch")
    after=after_values.pop()
    opts=dict(revision=REV,trust_remote_code=True,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(MODEL,**opts)
    def load():
        return AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,**opts).cuda().eval().requires_grad_(False)
    bf,star=load(),load()
    if args.dense_paper:
        from blockkv.dream_star_dense import calibrate as fit_dense
        fit_dense(bf,star,tok,root)
    else:
        calibrate(bf,star,tok,root)
    with (root/("calibration_manifest.json" if args.dense_paper else "calibration.pt")).open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    items=[]
    for r in rows:
        if args.pilot_only and r["id"]!=60:
            break
        i=r["id"]
        path=root/f"item_{i}.json"
        prompt=prefix+r["problem"]+suffix
        meta=dict(id=i,year=r["year"],gold=r["gold"],revision=REV,prompt=prompt,after_think=after,calibration_sha256=digest)
        if path.exists():
            item=read(path)
            if any(item.get(k)!=v for k,v in meta.items()):
                raise ValueError(f"Incompatible item {i}")
        else:
            print("Running",r["year"],i,flush=True)
            pending=root/f"bf16_{i}.partial.json"
            if pending.exists():
                checkpoint=read(pending)
                if checkpoint["meta"]!=meta:
                    raise ValueError(f"Incompatible BF16 checkpoint {i}")
                a=checkpoint["result"]
            else:
                a=trajectory(bf,star,tok,prompt,"bf16")
                atomic(pending,json.dumps(dict(meta=meta,result=a)))
            ref=(PILOT/f"item_{i}.json" if r["year"]==2024 else ARCH/str(r["year"])/"bf16"/f"item_{i}.json")
            if ref.exists():
                old=read(ref)
                if old["token_ids"]!=a["tokens"] or old["prompt"]!=prompt or old["revision"]!=REV:
                    raise ValueError(f"BF16 replay mismatch {i}")
                nfe=old.get("nfe")
                if r["year"]==2024:
                    nfe=read(saved/f"item_{i}.json")["bf16_nfe"]
                if nfe!=a["nfe"]:
                    raise ValueError(f"BF16 NFE mismatch {i}")
            b=trajectory(star,bf,tok,prompt,"star")
            for res in (a,b):
                res["pred"]=prediction(res["text"],after)
                res["correct"]=int(res["pred"] in r["gold"])
            if i==60:
                if not ref.exists() or not all(any(x["status"]=="paired" for x in z["blocks"]) for z in (a,b)):
                    raise ValueError("Pilot missing matched BF16 or remasking coverage")
                if a["pred"]!=read(saved/"item_60.json")["bf16_pred"]:
                    raise ValueError("Pilot scorer mismatch")
            item=dict(**meta,bf16=a,star=b)
            atomic(path,json.dumps(item,ensure_ascii=False))
            pending.unlink(missing_ok=True)
        items.append(item)
        reports(root,items)
        print(f"Verified {len(items)}/240, ID {i}, NFE {item['bf16']['nfe']} -> {item['star']['nfe']}",flush=True)
        # Reports need only lengths and block counters. Keep texts and token IDs on disk.
        for arm in ("bf16","star"):
            item[arm]["tokens"]=range(len(item[arm]["tokens"]))
            item[arm].pop("text",None)

if __name__=="__main__":
    main()

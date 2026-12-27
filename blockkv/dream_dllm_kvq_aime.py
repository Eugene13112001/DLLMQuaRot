"""AIME 2024 DreamReasoner b32: fit dLLM-KVQ, replay paired probes, or generate."""
import argparse
import copy
import re
import hashlib
import json
import math
from pathlib import Path

import torch
from blockkv.dream_dllm_kvq import calibrate, quantized_cache
from blockkv.dream_tom import MODEL, REV, save

PILOT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")
PRIOR = Path("out/aime2024/dreamreasoner8b_b32_qumix_t09_g16384_full_v1")
LONG = (61,62,63,76,78,80,85,88)
CONFIG = dict(model=MODEL,revision=REV,block=32,threshold=.9,cap=16384,
              method="native-prefix-trace-2bit-v1",group=32)


def answer(text, after):
    if after and "</think>" not in text:
        return None
    region = text.rsplit("</think>",1)[-1] if after else text
    matches = re.findall(r"\\boxed\s*\{\s*(\d{1,3})\s*\}",region)
    return int(matches[-1]) if matches else None


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_item(model,tok,policy,reference,mode, *, cache_transform=quantized_cache, scoring_per_block=1, quant_label='kvq'):
    prompt = reference["prompt"]
    ids = tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    n = ids.shape[1]
    every = mode in ("archive_bf16", "archive_kvq")
    generating_kvq = mode in ("full", "archive_kvq")
    saved = {p["offset"]:p for p in reference.get("probes", [])}
    visited = set()
    denoise_steps = {}
    mirror = None
    diagnostics = mirror_calls = scoring_calls = 0
    probes = []
    mask = model.config.mask_token_id
    native = model.forward
    cache_q = None
    states = []
    calls = extra = 0
    last = None

    def inspect(block,kw,start):
        nonlocal extra, diagnostics
        snapshots = states+[block]
        fill = [int(s.ne(mask).sum()) for s in snapshots]
        if every:
            candidates = {}
            stops = model.config.eos_token_id
            stops = set(stops if isinstance(stops,list) else [stops]) | {tok.eos_token_id}
            end = next((j for j,t in enumerate(block[0].tolist()) if start+j>=0 and t in stops),32)
            for e in range(1,len(states)):
                if fill[e]>8: break
                later = next((j for j in range(e+1,len(fill)) if fill[j]-fill[e]>=16),None)
                if later is None: continue
                fresh = ((states[e-1][0]==mask) & (states[e][0]!=mask)).nonzero().flatten().tolist()
                pos = next((z for z in fresh if start+z>=0 and z<end),None)
                if pos is not None:
                    candidates[start+pos] = dict(token=int(block[0,pos]),early_fill=fill[e],late_fill=fill[later])
                    break
        else:
            candidates = saved
        for offset,p in candidates.items():
            pos = offset-start
            if not 0<=pos<32:
                continue
            early = next(i for i in range(1,len(states)) if fill[i]==p["early_fill"]
                         and states[i-1][0,pos]==mask and states[i][0,pos]==p["token"])
            late = next(i for i in range(early+1,len(fill)) if fill[i]==p["late_fill"])
            for stage,i in (("early",early),("late",late)):
                hidden = snapshots[i].clone()
                hidden[0,pos] = mask
                row=dict(offset=offset,stage=stage,token=p["token"],fill=fill[i],
                         block_start=start, window=f"{offset//2048*2}-{offset//2048*2+2}K")
                for arm,c in (("bf16",mirror if mode=="archive_kvq" else kw["past_key_values"]),(quant_label,cache_q if cache_q is not None else kw["past_key_values"])):
                    prob=native(hidden,**dict(kw,store_kv=False,past_key_values=c)).logits[0,pos].float().softmax(-1)
                    row[arm+"_top"]=int(prob.argmax())
                    row[arm+"_p"]=float(prob[p["token"]])
                    if not math.isfinite(row[arm+"_p"]):
                        raise ValueError("Nonfinite probe")
                    extra+=1
                    diagnostics+=1
                if every:
                    probes.append(row)
                    continue
                original=p[stage+"_bf16"]
                if row["bf16_top"]!=original["top"] or abs(row["bf16_p"]-original["p"])>1e-4:
                    raise ValueError(f"BF16 probe mismatch at {offset} {stage}")
                row["qumix_top"]=p[stage+"_qumix"]["top"]
                row["qumix_p"]=p[stage+"_qumix"]["p"]
                probes.append(row)

    def observe(block,**kw):
        nonlocal cache_q,calls,extra,last,mirror,mirror_calls,scoring_calls
        start=int(kw["position_ids"][0,0])-n
        calls+=1
        raw=kw["past_key_values"]
        if mode=="archive_kvq" and mirror is None:
            mirror=copy.deepcopy(raw)
        eligible=(every and block.shape[1]==32 and start+32>0) or (mode=="probe" and any(start<=o<start+32 for o in saved))
        if eligible: visited.add(start)
        if every and not kw["store_kv"]:
            denoise_steps[start] = denoise_steps.get(start, 0) + 1
        if not kw["store_kv"] and (eligible or generating_kvq):
            if cache_q is None and raw.get_seq_length()>0:
                cache_q=cache_transform(model,native,block,kw,policy)
                extra+=scoring_per_block
                scoring_calls+=scoring_per_block
            if eligible:
                states.append(block.clone())
                last=(start,kw)
        if kw["store_kv"] and states:
            inspect(block,kw,start)
            states.clear()
            last=None
        if mode=="archive_kvq" and kw["store_kv"]:
            native(block,**dict(kw,past_key_values=mirror))
            mirror_calls+=1
        if generating_kvq and cache_q is not None:
            before=raw.get_seq_length()
            result=native(block,**dict(kw,past_key_values=cache_q))
            if kw["store_kv"]:
                # Keep newly produced native states for block-initial re-ranking.
                for i,layer in enumerate(cache_q.layers):
                    raw.update(layer.keys[:,:,before:],layer.values[:,:,before:],i)
            else:
                return result
        else:
            result=native(block,**kw)
        if kw["store_kv"]:
            cache_q=None
        return result

    model.forward=observe
    try:
        seq=model.block_diffusion_generate(input_ids=ids,block_length=32,max_new_tokens=16384,
            confidence_threshold=.9,temperature=0.,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        model.forward=native
    if last:
        start,kw=last
        final=states[-1].clone()
        visible=seq.sequences[:,n+start:n+start+32]
        final[:,:visible.shape[1]]=visible
        inspect(final,kw,start)
    stops=model.config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops])|{tok.eos_token_id}
    tokens=seq.sequences[0,n:].tolist()
    end=next((i for i,t in enumerate(tokens) if t in stops),len(tokens))
    if seq.nfe!=calls:
        raise ValueError("Native forward count mismatch")
    if mode=="probe" and (tokens[:end]!=reference["token_ids"] or
                          len(probes)!=2*len(saved) or {r["offset"] for r in probes}!=set(saved)):
        raise ValueError("Replay or probe coverage mismatch")
    probes = [r for r in probes if r["offset"]<end]
    paired = {r["block_start"] for r in probes}
    blocks = [dict(start=start,end=min(start+32,end),denoise_steps=denoise_steps.get(start,0),status="paired" if start in paired else
                   "no_eligible_pair" if start in visited else "no_snapshot")
              for start in range(-(n%32),end,32)] if every and end else []
    return dict(blocks=blocks,diagnostic_calls=diagnostics,mirror_calls=mirror_calls,
                scoring_calls=scoring_calls,token_ids=tokens[:end],text=tok.decode(tokens[:end],skip_special_tokens=True),
                gen_tokens=end,eos=end<len(tokens),nfe=calls,extra_calls=extra,probes=probes)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["fit","probe","full"])
    parser.add_argument("--out",type=Path,default=Path("out/aime2024/dream_dllm_kvq2_v1"))
    parser.add_argument("--id",type=int,choices=range(60,90))
    args=parser.parse_args()
    import fcntl
    from transformers import AutoTokenizer,AutoModelForCausalLM
    args.out.mkdir(parents=True,exist_ok=True)
    lock=(args.out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=args.out/"policy.json"
    if args.mode=="fit" and path.exists():
        assert read(path)["config"]==CONFIG
        print("Policy already fitted",path)
        return
    if args.mode!="fit" and not path.exists():
        parser.error("Run fit first")
    opts=dict(revision=REV,local_files_only=True,trust_remote_code=True)
    tok=AutoTokenizer.from_pretrained(MODEL,**opts)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    if args.mode=="fit":
        from datasets import load_dataset
        examples=load_dataset("openai/gsm8k","main",split="train[:16]")
        result=calibrate(model,tok,examples)
        save(path,dict(config=CONFIG,calibration_split="openai/gsm8k main train[:16]",**result))
        print("Saved",path)
        return
    artifact=read(path)
    assert artifact["config"]==CONFIG
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    policy=artifact["policy"]
    ids=[args.id] if args.id is not None else (LONG if args.mode=="probe" else range(60,90))
    items=[]
    for i in ids:
        dest=args.out/f"{args.mode}_{i}.json"
        if not dest.exists():
            ref=read(PILOT/f"item_{i}.json")
            prior=read(PRIOR/f"item_{i}.json")
            if ref["id"]!=i or prior["id"]!=i or not ref["matches_reference"] or ref["revision"]!=REV:
                raise ValueError("Invalid BF16 reference")
            pred=answer(ref["text"],prior["after_think"])
            if pred!=prior["bf16_pred"] or ref["gen_tokens"]!=prior["bf16_tokens"]:
                raise ValueError("Incompatible scorer or baseline")
            result=run_item(model,tok,policy,ref,args.mode)
            if args.mode=="probe" and result["nfe"]!=prior["bf16_nfe"]:
                raise ValueError("BF16 NFE mismatch")
            prediction=answer(result["text"],prior["after_think"])
            save(dest,dict(config=CONFIG,mode=args.mode,id=i,policy_hash=digest,gold=prior["gold"],
                           pred=prediction,correct=int(prediction==prior["gold"]),bf16_correct=int(pred==prior["gold"]),
                           bf16_nfe=prior["bf16_nfe"],bf16_tokens=ref["gen_tokens"],
                           delta_nfe=result["nfe"]-prior["bf16_nfe"],
                           executed_nfe=result["nfe"]+result["extra_calls"],**result))
        item=read(dest)
        if (item["policy_hash"],item["id"],item["config"],item["mode"])!=(digest,i,CONFIG,args.mode):
            raise ValueError(f"Incompatible saved result {dest}")
        items.append(item)
        print("Verified",args.mode,i,"NFE",item["nfe"],flush=True)
    if args.mode=="full":
        bf_nfe=sum(r["bf16_nfe"] for r in items)
        print("Executed passes including block-initial scoring: tax %",
              100*(sum(r["executed_nfe"] for r in items)/bf_nfe-1))
        print("BF16 / KVQ correct:",sum(r["bf16_correct"] for r in items),sum(r["correct"] for r in items),
              "of",len(items),"NFE tax %",100*sum(r["delta_nfe"] for r in items)/sum(r["bf16_nfe"] for r in items))
    else:
        import statistics
        for stage in ("early","late"):
            for window in ("0-2K","6-8K"):
                for arm in ("kvq","qumix"):
                    rates=[]
                    for item in items:
                        rows=[p for p in item["probes"] if p["stage"]==stage and p["window"]==window and p["bf16_top"]==p["token"]]
                        if rows:
                            rates.append(sum(p[arm+"_top"]!=p["token"] for p in rows)/len(rows))
                    print(stage,window,arm,"n IDs",len(rates),"changed %",100*statistics.mean(rates) if rates else None)


if __name__=="__main__":
    main()

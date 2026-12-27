"""Replay annotated K4/V4 trajectories and probe the identical masked blocks with BF16."""
import copy
import gzip
import hashlib
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path("out/aime2019_2026").resolve()
QM = BASE / "dream_qumix_k4v4_decodecal_240_v1"
KV = BASE / "dream_kvq4_trace_dreamreasoner_aime90_v1"
OUT = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(KV/"src"), str(BASE/"dream_star_kvq_paper_v2_9e7d697bfa96/python_deps"), str(Path.cwd())]
sys.path.extend(str(BASE/name) for name in ("dream_qumix_decodecal64x512_g128_b32_aime8_v2","dream_qumix_b32_t09_g16384_holdout7_v1"))
from blockkv import dream_dllm_kvq as kv
from blockkv.dream_tom import MODEL, REV
from blockkv.dream_dllm_kvq_aime import answer

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load_qumix():
    p = QM / "quant_runner_k4v4.py"
    spec = importlib.util.spec_from_file_location("attn_archived_qm",p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = QM / "calibration_k4v4.pt"
    obj = torch.load(path, map_location="cpu", weights_only=True)
    assert obj["config"]["key_budget"] == obj["config"]["value_bits"] == 4
    return module, [tuple(t.cuda() for t in layer) for layer in obj["params"]], digest(path.read_bytes())

def decision(gen, logits, block, mask, step):
    tokens, prob = gen.sample_with_temperature_topk_topp(logits,temperature=0.,top_k=0,top_p=1.)
    take = gen._select_transfer_index("low_confidence_dynamic",block==mask,tokens,prob,
        gen.get_num_transfer_tokens(32,32),step,.9,.35,force_accept=step==31)
    return tokens, prob, take

def measurements(model, native, block, kw, positions):
    """Mean of the per-head softmax, normalized over prefix AND live block."""
    raw, pairs = kv.initial_qk(model,native,block,kw)
    start = int(kw["position_ids"][0,0])
    assert bool(kw["attention_mask"].bool().all())
    acc = None
    for i,(q,k) in enumerate(pairs):
        keys = torch.cat((kw["past_key_values"].layers[i].keys,k),2) if start else k
        assert keys.shape[2] == start + block.shape[1]
        scores = kv.logits(q[:,:,positions],keys)
        weights = scores.softmax(-1).mean((0,1))
        acc = weights if acc is None else acc+weights
    return raw, acc/len(pairs)

def attention_row(tok, seq, n, start, bf, q):
    assert torch.allclose(bf.sum(),bf.new_tensor(1.),atol=1e-4)
    assert torch.allclose(q.sum(),q.new_tensor(1.),atol=1e-4)
    a,b = bf[:start],q[:start]
    def top(x):
        return x.topk(min(10,len(x))).indices.tolist()
    x,y = top(a),top(b)
    def describe(i):
        return dict(abs0=i,source="prompt" if i<n else "generation",gen0=i-n if i>=n else None,
                    token_id=seq[i],text=tok.decode([seq[i]],skip_special_tokens=False),
                    context=tok.decode(seq[max(0,i-3):min(start,i+4)],skip_special_tokens=False),
                    bf16=float(a[i]),quant=float(b[i]),delta=float(b[i]-a[i]))
    positions = dict.fromkeys(x+y+top((b-a).abs()))
    return dict(bf_top=x,quant_top=y,top_intersection=len(set(x)&set(y)),
                prefix_mass=[float(a.sum()),float(b.sum())],prompt_mass=[float(a[:n].sum()),float(b[:n].sum())],
                total_variation=float((bf-q).abs().sum()/2),prefix_tokens=[describe(i) for i in positions])

def ids_where(x):
    return x[0].nonzero().flatten().tolist()

@torch.inference_mode()
def replay(model,tok,gen,c,policy,qmodule,params,source,branch=None):
    item,prompt=source
    expected=item["token_ids"]
    prompt_ids=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    n=prompt_ids.shape[1]
    seq=prompt_ids[0].tolist()+expected
    native=model.forward
    quant_cache=mirror=None
    hooks=[]
    is_qm=c["mode"]=="qumix_k4v4"
    obs=qmodule.Observer(model,params,n,set()) if is_qm else None
    if obs:
        obs.inspect=lambda *args: None
        hooks=[l.self_attn.k_norm.register_forward_hook(obs.capture(i)) for i,l in enumerate(model.model.layers)]
    mask=model.config.mask_token_id
    target={n+i for i in c["query_offsets"]}
    states=[]
    branch_event=None
    active_start=-1
    step=-1
    latest=None
    intervened=False
    commits=[]
    def observe(block,**kw):
        nonlocal mirror,quant_cache,active_start,step,latest,branch_event,intervened
        cache=kw["past_key_values"]
        if mirror is None:
            mirror=copy.deepcopy(cache)
        start=int(kw["position_ids"][0,0])
        if start!=active_start:
            active_start,step=start,-1
        if kw["store_kv"]:
            if branch is None or not intervened:
                lo=max(n,start)
                hi=min(len(seq),start+block.shape[1])
                if hi>lo and block[0,lo-start:hi-start].tolist()!=seq[lo:hi]:
                    raise RuntimeError(f"archive mismatch at block {start}")
            bf_result=native(block,**dict(kw,past_key_values=mirror))
            if obs:
                result=obs(block,**kw)
                # The independent exact mirror replaces this archive diagnostic buffer.
                for chunks in obs.raw: chunks.clear()
            elif quant_cache is not None:
                result=native(block,**dict(kw,past_key_values=quant_cache))
                for i,l in enumerate(quant_cache.layers):
                    cache.update(l.keys[:,:,start:],l.values[:,:,start:],i)
            else:
                result=native(block,**kw)
            quant_cache=None
            return bf_result
        step+=1
        if branch and (start,step)==(branch["start"],branch["step"]):
            assert block[0].tolist()==branch["state"]
        if not obs and quant_cache is None and start:
            quant_cache=kv.quantized_cache(model,native,block,kw,policy)
        qkw=dict(kw,past_key_values=quant_cache if quant_cache is not None else cache)
        bfkw=dict(kw,past_key_values=mirror)
        result=native(block,**bfkw)
        positions=[p for p in range(block.shape[1]) if start+p in target and int(block[0,p])==mask]
        if branch is not None or not positions:
            return result
        bf,ba=measurements(model,native,block,bfkw,positions)
        quant,qa=measurements(model,native,block,qkw,positions)
        if not torch.equal(result.logits,bf):
            raise RuntimeError("Instrumented BF16 logits differ from native replay")
        bt,bp,bs=decision(gen,bf,block,mask,step)
        qt,qp,qs=decision(gen,quant,block,mask,step)
        latest=(start,step,bt,bs)
        for j,p in enumerate(positions):
            row=dict(prompt_length=n,archived_token=expected[start+p-n],start_abs0=start,step1=step+1,query_gen0=start+p-n,p=p,
                     visible=block[0].tolist(),bf_take=ids_where(bs),q_take=ids_where(qs),
                     bf_candidates=bt[0].tolist(),q_candidates=qt[0].tolist(),
                     masked_id=mask,bf_p=float(bp[0,p]),q_p=float(qp[0,p]),
                     attention=attention_row(tok,seq,n,start,ba[j],qa[j]))
            dep = next((dep for dep in c["dependencies"] if start+p-n in dep["result_offsets"]),None)
            if dep:
                row["operation"]=dep.get("operation","sum")
                row["operands"]=[dict(gen0=u,text=tok.decode([seq[n+u]]),
                    attn_bf=float(ba[j,n+u]) if n+u<start+32 else None,
                    attn_q=float(qa[j,n+u]) if n+u<start+32 else None,
                    visible=(n+u<start or (n+u<start+32 and int(block[0,n+u-start])!=mask)),
                    q_now=n+u-start in row["q_take"],bf_now=n+u-start in row["bf_take"]) for u in dep["operand_offsets"]]
            # Follow one extra quantized forward with every native neighbour committed.
            others=bs.clone()
            others[0,p]=False
            if bs[0,p] and not qs[0,p] and bt[0,p]==qt[0,p] and others.any():
                if qs.any():
                    qalt=torch.where(qs,qt,block)
                    qnext=native(qalt,**qkw).logits
                    qtok,qprob,_=decision(gen,qnext,qalt,mask,min(31,step+1))
                    row.update(q_next_top=int(qtok[0,p]),q_next_p=float(qprob[0,p]))
                alt=torch.where(others,bt,block)
                new=native(alt,**bfkw).logits
                nt,np,_=decision(gen,new,alt,mask,min(31,step+1))
                row.update(held_top=int(nt[0,p]),held_p=float(np[0,p]),
                           held_old_token_p=float(new[0,p].float().softmax(-1)[qt[0,p]]),
                           neighbours=ids_where(others))
                linked=any(o["q_now"] and o["bf_now"] for o in row.get("operands",[]))
                if nt[0,p]!=qt[0,p] and (branch_event is None or (linked and not branch_event["linked"])):
                    branch_event=dict(linked=linked,start=start,step=step,p=p,state=block[0].tolist(),token=int(qt[0,p]))
            states.append(row)
        return result

    select=gen._select_transfer_index
    def verify_or_hold(*args,**kw):
        nonlocal intervened
        take=select(*args,**kw)
        if latest is not None and latest[:2]==(active_start,step) and not torch.equal(latest[3],take):
            raise RuntimeError("Diagnostic selection differs from native decoder")
        if branch and (active_start,step)==(branch["start"],branch["step"]):
            p=branch["p"]
            assert args[1][0].tolist()==[x==mask for x in branch["state"]]
            assert take[0,p] and int(args[2][0,p])==branch["token"] and take.sum()>1
            take=take.clone()
            take[0,p]=False
            intervened=True
        positions=ids_where(take & args[1])
        commits.append([active_start-n,step+1,positions])
        return take
    # Diagnostics call the unmodified selector; wrapping only the generation call
    # would also intercept the BF16 counterfactual, so use a separate namespace.
    from types import SimpleNamespace
    diagnostic=SimpleNamespace(**vars(gen))
    generator=gen
    gen=diagnostic
    model.forward=observe
    generator._select_transfer_index=verify_or_hold
    try:
        res=model.block_diffusion_generate(input_ids=prompt_ids,max_new_tokens=16384,block_length=32,
                temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        generator._select_transfer_index=select
        model.forward=native
        for h in hooks: h.remove()
    tokens=res.sequences[0,n:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    tokens=tokens[:next((j for j,t in enumerate(tokens) if t in stops),len(tokens))]
    if branch is None:
        assert int(res.nfe)==c["expected_nfe"]
        assert tokens==expected and {r["query_gen0"] for r in states}==set(c["query_offsets"])
    else:
        assert intervened
    after=item["after_think"]
    pred=answer(tok.decode(tokens,skip_special_tokens=True),after)
    if branch is None:
        assert (pred in c["gold"])==bool(c["correct"])
    if branch is None:
        times={start+p:step for start,step,pp in commits for p in pp}
        for row in states:
            u=row["query_gen0"]
            row["query_commit_step"]=times[u]
            for operand in row.get("operands",[]):
                v=operand["gen0"]
                operand["commit_step"]=times[v]
                if row["start_abs0"] <= n+v < row["start_abs0"]+32:
                    assert operand["visible"]==(times[v]<row["step1"])
    return states,branch_event,dict(pred=pred,correct=pred in c["gold"],length=len(tokens),nfe=int(res.nfe),commit_order=commits)

def summarize():
    import csv
    rows=[]
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path,"rt",encoding="utf8") as f:
            item=json.load(f)
        c=item["case"]
        for r in item["states"]:
            p=r["p"]
            a=r["attention"]
            op=r.get("operands",[])
            rows.append(dict(id=c["id"],mode=c["mode"],kind=c["kind"],bf16_correct=c["bf16_correct"],
                    quant_correct=c["correct"],query_gen0=r["query_gen0"],step=r["step1"],
                    start=r["start_abs0"],fill=32-r["visible"].count(r["masked_id"]),query_token=r["archived_token"],trajectory="bf16",
                    span_role=r.get("operation","other"),operand_hidden=sum(not o["visible"] for o in op),
                    operand_joint=any(o["bf_now"] and o["q_now"] for o in op),
                    bf_take=p in r["bf_take"],q_take=p in r["q_take"],same_candidate=r["bf_candidates"][p]==r["q_candidates"][p],
                    bf_p=r["bf_p"],q_p=r["q_p"],prefix_bf=a["prefix_mass"][0],prefix_q=a["prefix_mass"][1],
                    top10_shared=a["top_intersection"],tv=a["total_variation"],
                    tested="held_top" in r,changed=r.get("held_top",r["q_candidates"][p])!=r["q_candidates"][p]))
    def save(name,records,fields):
        temp=OUT/(name+".tmp")
        with temp.open("w",encoding="utf8",newline="") as stream:
            w=csv.DictWriter(stream,fieldnames=fields)
            w.writeheader()
            w.writerows(records)
        temp.replace(OUT/name)
    if not rows: return
    save("passes.csv",rows,rows[0].keys())
    # One nearest positive control for each arithmetic-result decision at fixation.
    # Require the same method, operation and exact block fill. Allow reuse, report misses.
    candidates=[r for r in rows if r["kind"]=="verified_sum" and r["span_role"]=="sum" and r["bf_take"]]
    matches=[]
    for r in rows:
        if r["kind"]!="verified_step" or r["span_role"]!="sum" or not r["bf_take"]: continue
        choices=[v for v in candidates if v["id"]!=r["id"] and (r["mode"],r["fill"])==(v["mode"],v["fill"])]
        v=min(choices,key=lambda v:(v["query_token"]!=r["query_token"],abs(v["query_gen0"]-r["query_gen0"]),v["id"])) if choices else {}
        matches.append(dict(id=r["id"],mode=r["mode"],gen0=r["query_gen0"],fill=r["fill"],control_id=v.get("id"),
                            control_gen0=v.get("query_gen0"),error_tv=r["tv"],control_tv=v.get("tv"),
                            error_joint=r["operand_joint"],control_joint=v.get("operand_joint")))
    save("matched_sums.csv",matches,["id","mode","gen0","fill","control_id","control_gen0","error_tv","control_tv","error_joint","control_joint"])

def main():
    conf=dict(revision=REV,local_files_only=True,trust_remote_code=True)
    tok=AutoTokenizer.from_pretrained(MODEL,**conf)
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit(".",1)[0]+".generation_utils")
    qmodule,params,cal_sha=load_qumix()
    pp=KV/"policy.json"
    policy=read(pp)
    assert policy["v_bits"]==4 and not getattr(model.config,"use_sliding_window",False)
    for c in read(OUT/"cases.json"):
        path=OUT/f"{c['id']}_{c['mode']}.json.gz"
        if path.exists(): continue
        i=c["id"]
        ref=read(KV/f"kvq_{i}.json")
        prompt=ref["meta"]["prompt"]
        item=read(KV/f"bf16_{i}.json")
        item["after_think"]=ref["meta"]["after_think"]
        if c["mode"]=="qumix_k4v4":
            assert read(QM/f"qumix_{i}.json")["calibration_sha256"]==cal_sha
        else:
            assert ref["meta"]["policy_hash"]==digest(pp.read_bytes())
        assert digest(prompt.encode())==c["prompt_sha"]
        assert digest(json.dumps(item["token_ids"],separators=(",",":")).encode())==c["token_sha"]
        states,event,control=replay(model,tok,gen,c,policy["policy"],qmodule,params,(item,prompt))
        changed=None
        if event:
            _,_,changed=replay(model,tok,gen,c,policy["policy"],qmodule,params,(item,prompt),branch=event)
        tmp=path.with_suffix(".partial")
        with gzip.open(tmp,"wt",encoding="utf8") as f:
            json.dump(dict(case=c,states=states,event=event,control=control,intervention=changed),f,ensure_ascii=False)
        tmp.replace(path)
        print(i,c["mode"],"passes x positions",len(states),"branch",changed,flush=True)
    summarize()

if __name__=="__main__":
    main()

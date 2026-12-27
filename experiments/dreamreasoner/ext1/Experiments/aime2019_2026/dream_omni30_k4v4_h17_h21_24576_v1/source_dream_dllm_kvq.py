"""2-bit dLLM-KVQ research QDQ for DreamReasoner's native b32 prefix cache."""
import copy
import math
from contextlib import ExitStack

import torch

GROUP = 32
CANDIDATES = [("error", 0)] + [(score, p) for p in (1, 2, 4)
                                for score in ("error", "attention", "hybrid")]


def qdq(x, lo, hi):
    scale = (hi - lo) / 15
    code = ((x - lo) / scale.clamp_min(1e-30)).round().clamp(0, 15)
    return lo + code * scale


def values(v):
    groups = v.float().unflatten(-1, (-1, GROUP))
    return qdq(groups, groups.amin(-1, keepdim=True),
               groups.amax(-1, keepdim=True)).flatten(-2).to(v.dtype)


def keys(k, attention, rule):
    """Native post-RoPE [batch, KV heads, time, head dim]. Protect whole tokens."""
    kind, keep = rule
    if (kind, keep) not in CANDIDATES:
        raise ValueError(rule)
    g = k.float().unflatten(2, (-1, GROUP))
    base = qdq(g, g.amin(3, keepdim=True), g.amax(3, keepdim=True))
    if not keep:
        return base.flatten(2, 3).to(k.dtype)
    err = (g-base).square().sum((1,4)).sqrt()
    if kind == "error":
        ranking = err
    else:
        att = attention.unflatten(-1, (-1,GROUP))
        ranking = att if kind == "attention" else att * err
    indices = ranking.argsort(descending=True, stable=True)[..., :keep]
    mask = torch.zeros_like(ranking, dtype=torch.bool).scatter_(-1, indices, True)[:,None,:,:,None]
    lo = g.masked_fill(mask, math.inf).amin(3, keepdim=True)
    hi = g.masked_fill(mask, -math.inf).amax(3, keepdim=True)
    return torch.where(mask, g, qdq(g,lo,hi)).flatten(2,3).to(k.dtype)


def logits(q, k):
    # Grouped-query attention without expanding the KV heads.
    qg = q.float().unflatten(1,(k.shape[1],-1))
    return (torch.einsum("bhgtd,bhsd->bhgts", qg, k.float()) /
            math.sqrt(k.shape[-1])).flatten(1,2)


def shallow_cache(cache):
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


def initial_qk(model, forward, block, kw):
    pairs = [{} for _ in model.model.layers]
    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            for name, module in (("q",layer.self_attn.q_norm),("k",layer.self_attn.k_norm)):
                def hook(_, args, out, i=i, name=name):
                    pairs[i][name] = out.transpose(1,2)
                stack.callback(module.register_forward_hook(hook).remove)
        out = forward(block, **dict(kw,store_kv=False))
    result = []
    for layer, pair in zip(model.model.layers,pairs):
        cos,sin = model.model.rotary_emb(pair["q"], kw["position_ids"])
        result.append(layer.self_attn.rotary_fn(pair["q"],pair["k"],cos,sin))
    return out.logits, result


def importance(pair, cached_keys):
    q, current = pair
    joined = torch.cat((cached_keys,current),2)
    return logits(q,joined).softmax(-1)[...,:cached_keys.shape[2]].mean((1,2))


def quantized_cache(model, forward, block, kw, policy):
    cache = kw["past_key_values"]
    result = shallow_cache(cache)
    _, pairs = initial_qk(model,forward,block,kw)
    if len(policy)!=len(result.layers) or len(pairs)!=len(policy):
        raise ValueError("Policy and prefix cache layer counts differ")
    for layer, pair, rule in zip(result.layers,pairs,policy):
        att = importance(pair,layer.keys) if rule[0]!="error" else None
        layer.keys = keys(layer.keys,att,rule)
        layer.values = values(layer.values)
    return result


def trace_assignment(forward, gold, mask, rounds=3):
    """Four reveal steps; duplicate slots turn the capacitated flow into assignment."""
    from scipy.optimize import linear_sum_assignment
    slots = torch.arange(gold.numel(),device=gold.device) * 4 // gold.numel()
    assignment = slots.clone()
    for _ in range(rounds):
        scores = []
        for step in range(4):
            block = torch.where(assignment<step,gold,mask)
            lp = forward(block).float().log_softmax(-1)
            scores.append(lp.gather(-1,gold[:,None]).squeeze(-1))
        cost = -torch.stack(scores,1)[:,slots]
        row,col = linear_sum_assignment(cost.cpu().numpy())
        new = assignment.clone()
        new[row.tolist()] = slots[col.tolist()]
        if torch.equal(new,assignment):
            break
        assignment = new
    return assignment


def metrics(out, ref, scores, target):
    delta = out.float() - ref.float()
    distance = (delta-delta.mean(-1,keepdim=True)).square().mean().sqrt()
    log_a, log_b = target.log_softmax(-1),scores.log_softmax(-1)
    kl = (log_a.exp()*(log_a-log_b)).sum(-1).mean()
    top1 = (target.argmax(-1)==scores.argmax(-1)).float().mean()
    n = min(5,target.shape[-1])
    a,b = target.topk(n).indices,scores.topk(n).indices
    recall = (a[...,None]==b[...,None,:]).any(-1).float().mean()
    return torch.stack((-distance,-kl,top1,recall))


def calibrate(model, tok, examples):
    """Each record intervenes in one layer, on masked positions only."""
    from transformers import DynamicCache
    mask = model.config.mask_token_id
    nl = len(model.model.layers)
    totals = torch.zeros(nl,len(CANDIDATES),5,device=model.device,dtype=torch.float64)
    traces = []
    for example in examples:
        prompt = tok.apply_chat_template([dict(role="user",content=example["question"])],
            tokenize=True,add_generation_prompt=True,enable_thinking=True,return_tensors="pt")
        if not isinstance(prompt,torch.Tensor):
            prompt = prompt["input_ids"]
        answer_ids = tok.encode(example["answer"],add_special_tokens=False)
        start = (-prompt.numel()) % GROUP
        if len(answer_ids)<start+GROUP:
            continue
        prefix = torch.cat((prompt.flatten(),torch.tensor(answer_ids[:start],dtype=torch.long))).to(model.device)[None]
        gold = torch.tensor(answer_ids[start:start+GROUP],device=model.device)
        n = prefix.shape[1]
        pos = torch.arange(n,device=model.device)
        cache = DynamicCache()
        model(prefix, position_ids=pos[None],attention_mask=(pos[:,None]//GROUP>=pos[None,:]//GROUP)[None],
              past_key_values=cache,use_cache=True,store_kv=True)
        kw = dict(position_ids=(n+torch.arange(GROUP,device=model.device))[None],
                  attention_mask=torch.ones(1,GROUP,n+GROUP,device=model.device,dtype=torch.bool),
                  past_key_values=cache,use_cache=True,store_kv=False)
        alloc = trace_assignment(lambda x:model(x[None],**kw).logits[0],gold,mask)
        init = torch.full_like(gold,mask)[None]
        _, pairs = initial_qk(model,model.forward,init,kw)
        attention = [importance(pair,l.keys) for pair,l in zip(pairs,cache.layers)]
        for step in (1,3):
            active = alloc>=step
            block = torch.where(active,mask,gold)[None]
            ref,pairs = initial_qk(model,model.forward,block,kw)
            for i,(layer,(q,current)) in enumerate(zip(cache.layers,pairs)):
                q = q[:,:,active]
                exact = logits(q,torch.cat((layer.keys,current),2))
                trial = shallow_cache(cache)
                trial.layers[i].values = values(layer.values)
                base = None
                for j,rule in enumerate(CANDIDATES):
                    k = keys(layer.keys,attention[i],rule)
                    trial.layers[i].keys = k
                    out = model(block,**dict(kw,past_key_values=trial)).logits[:,active]
                    score = logits(q,torch.cat((k,current),2))
                    metric = metrics(out,ref[:,active],score,exact)
                    if not j:
                        base = metric
                    gain = metric-base
                    totals[i,j,:4] += gain
                    totals[i,j,4] += gain[0]>0
        traces.append(dict(prefix_ids=prefix.flatten().tolist(),gold=gold.tolist(),assignment=alloc.tolist()))
        print("Calibration example",len(traces),flush=True)
    if len(traces)<2:
        raise ValueError("Need at least two usable held-out calibration pairs")
    stats=(totals/(2*len(traces))).cpu()
    if not torch.isfinite(stats).all():
        raise ValueError("Nonfinite calibration metrics")
    utility = stats[:,:,:4] @ torch.tensor([1.,.001,.10,.05],dtype=stats.dtype)
    # Payload-only cap from Appendix A.6. Metadata and QDQ working buffers excluded.
    k_bits = torch.tensor([2 + (16-2)*keep/GROUP for _,keep in CANDIDATES])
    utility[:,k_bits > 4.9] = -math.inf
    utility[stats[:,:,4]<.5] = -math.inf
    utility[:,0] = 0
    selected = utility.argmax(1)
    return dict(policy=[CANDIDATES[j] for j in selected.tolist()],traces=traces,
                k_payload_bits_per_layer=k_bits[selected].tolist(),v_payload_bits=2,
                candidates=CANDIDATES, metrics=stats.tolist(),records_per_layer=2*len(traces))

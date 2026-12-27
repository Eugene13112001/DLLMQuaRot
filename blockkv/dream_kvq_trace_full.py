"""TRACE calibration on eight complete mixed-chat trajectories for the native prefix cache."""
import random
import torch
from blockkv.dream_dllm_kvq import (
    CANDIDATES, GROUP, importance, initial_qk, keys, logits, trace_assignment,
)


def pack(model,tok,data):
    rng=random.Random(20261201)
    # Stratify eight samples to realize the published sampling weights exactly.
    for bucket,count in (("instruction",4),("qa",2),("code",2)):
        group=data[bucket][:]
        rng.shuffle(group)
        selected=0
        for row in group:
            ids=tok.apply_chat_template([dict(role="user",content=row["question"])],
                    tokenize=True,add_generation_prompt=True,enable_thinking=True)
            if not isinstance(ids,list):
                ids=ids["input_ids"]
            p=torch.tensor(ids,device=model.device).flatten()
            a=tok.encode(row["answer"],add_special_tokens=False)+[tok.eos_token_id]
            a=a[:len(a)//GROUP*GROUP]
            if not a or len(a)+len(p)>model.config.max_position_embeddings:
                continue
            yield bucket,row["index"],p,torch.tensor(a,device=model.device)
            selected+=1
            if selected==count:
                break
        if selected!=count:
            raise ValueError(f"{bucket}: only {selected}/{count} eligible examples")


def distances(scores,target):
    delta=scores-target
    rms=(delta-delta.mean(-1,keepdim=True)).square().mean().sqrt()
    a,b=target.log_softmax(-1),scores.log_softmax(-1)
    kl=(a.exp()*(a-b)).sum(-1).mean()
    top=(target.argmax(-1)==scores.argmax(-1)).float().mean()
    n=min(5,scores.shape[-1])
    i,j=target.topk(n).indices,scores.topk(n).indices
    recall=(i[...,None]==j[...,None,:]).any(-1).float().mean()
    return torch.stack((-rms,-kl,top,recall))


@torch.inference_mode()
def calibrate(model,tok,data):
    from transformers import DynamicCache
    mask=model.config.mask_token_id
    layers=len(model.model.layers)
    totals=torch.zeros(layers,len(CANDIDATES),5,device=model.device,dtype=torch.float64)
    records=0
    traces=[]
    for bucket,index,prompt,answer in pack(model,tok,data):
        sequence=torch.cat([prompt,answer])
        trace=dict(bucket=bucket,index=index,prompt=prompt.tolist(),answer=answer.tolist(),blocks=[])
        for start in range(len(prompt)//GROUP*GROUP,len(sequence),GROUP):
            end=min(start+GROUP,len(sequence))
            pos=torch.arange(start,device=model.device)
            cache=DynamicCache()
            if start:
                model(sequence[:start][None],position_ids=pos[None],attention_mask=(pos[:,None]//GROUP>=pos[None,:]//GROUP)[None,None],
                      past_key_values=cache,use_cache=True,store_kv=True)
            kw=dict(position_ids=torch.arange(start,end,device=model.device)[None],
                    attention_mask=torch.ones(1,1,end-start,end,device=model.device,dtype=torch.bool),
                    past_key_values=cache,use_cache=True,store_kv=False)
            offset=max(len(prompt)-start,0)
            fixed=sequence[start:start+offset]
            gold=sequence[start+offset:end]
            def block(x):
                return torch.cat([fixed,x])[None]
            def forward(x):
                return model(block(x),**kw).logits[0,offset:]
            alloc=trace_assignment(forward,gold,mask,rounds=3)
            trace["blocks"].append(dict(start=start,offset=offset,assignment=alloc.tolist()))
            if not start:
                continue  # no prefix K to quantize
            _, initial=initial_qk(model,model.forward,block(torch.full_like(gold,mask)),kw)
            weights=[importance(qk,l.keys) for qk,l in zip(initial,cache.layers)]
            for step in alloc.unique().tolist():
                active=alloc>=step
                state=block(torch.where(active,mask,gold))
                whole=torch.cat([sequence[:start][None],state],dim=1)
                pos_full=torch.arange(end,device=model.device)
                _,reference=initial_qk(model,model.forward,whole,dict(position_ids=pos_full[None],
                    attention_mask=(pos_full[:,None]//GROUP>=pos_full[None,:]//GROUP)[None,None],use_cache=False))
                _,reused=initial_qk(model,model.forward,state,kw)
                for i,((rq,rk),(q,k)) in enumerate(zip(reference,reused)):
                    exact=logits(rq[:,:,start+offset:][:,:,active],rk)
                    q=q[:,:,offset:][:,:,active]
                    base=None
                    for j,rule in enumerate(CANDIDATES):
                        trial=keys(cache.layers[i].keys,weights[i],rule)
                        metric=distances(logits(q,torch.cat([trial,k],dim=2)),exact)
                        if j==0:
                            base=metric
                        gain=metric-base
                        totals[i,j,:4]+=gain
                        totals[i,j,4]+=(gain[0]>0)
                records+=1
        traces.append(trace)
        print("TRACE",bucket,index,"blocks",len(trace["blocks"]),flush=True)
    stats=(totals/records).cpu()
    if len(traces)!=8 or not records or not stats.isfinite().all():
        raise ValueError("Invalid TRACE diagnostics")
    bits=torch.tensor([2+14*n/GROUP for _,n in CANDIDATES])
    score=stats[:,:,:4] @ stats.new_tensor([1,.001,.1,.05])-.001*(bits-2)
    score[:,bits>4.9]=-torch.inf
    score[stats[:,:,4]<.5]=-torch.inf
    score[:,0]=0
    choice=score.argmax(1).tolist()
    return dict(policy=[CANDIDATES[i] for i in choice],traces=traces,records_per_layer=records,
                candidates=CANDIDATES,metrics=stats.tolist(),k_bits=[bits[i].item() for i in choice],v_bits=2)


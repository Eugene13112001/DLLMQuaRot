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
            native(block,**dict(kw,past_key_values=mirror))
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
            return result
        step+=1
        if branch and (start,step)==(branch["start"],branch["step"]):
            assert block[0].tolist()==branch["state"]
        if not obs and quant_cache is None and start:
            quant_cache=kv.quantized_cache(model,native,block,kw,policy)
        qkw=dict(kw,past_key_values=quant_cache if quant_cache is not None else cache)
        result=native(block,**qkw)
        def check_bf():
            bf=native(block,**dict(kw,past_key_values=mirror)).logits
            return decision(diagnostic,bf,block,mask,step)
        if start-n==branch["target"]:
            if step==0:
                assert block[0].tolist()==branch["initial"]
            return native(block,**dict(kw,past_key_values=mirror))
        return result

    select=gen._select_transfer_index
    def verify_or_hold(*args,**kw):
        nonlocal intervened
        take=select(*args,**kw)
        take=record(take,args,latest,active_start,step,n,branch)
        intervened=branch["changed"]>0
        return take
    generator=gen
    diagnostic=SimpleNamespace(**vars(gen))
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
    if branch["name"]=="control":
        assert tokens==expected, "Control differs from archived token sequence"
        assert int(res.nfe)==item["qumix_nfe" if is_qm else "nfe"]
    else:
        if not intervened: assert tokens==expected
    assert all(branch["tokens_by_pos"].get(i)==t for i,t in enumerate(tokens)), "Committed token mismatch"
    branch["tokens"]=tokens
    after=item["after_think"] if is_qm else item["meta"]["after_think"]
    pred=answer(tok.decode(tokens,skip_special_tokens=True),after)
    if branch is None:
        assert (pred in c["gold"])==bool(c["correct"])
    return states,branch_event,dict(pred=pred,correct=pred in c["gold"],length=len(tokens),nfe=int(res.nfe))

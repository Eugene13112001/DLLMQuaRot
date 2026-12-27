def update(row,r):
    n=r['passes'];base=row['chosen'];plan=r['plan']
    if plan['first'] and not r['edits']:
        x=r['ref'][n-1]
        assert all(x[k]==row[k] for k in ('block','step','hidden','q','chosen','tokens')),(n,'prefix drift')
        if n==plan['first']:assert x['probs']==row['probs'],(n,'probability drift')
    ch=plan['choice'] if n==plan['first'] else base
    if ch!=base:
        assert len(ch)==len(base)==1
        if plan['first'] and not r['edits']:assert n==plan['first'] and ch==plan['choice']
        r['edits']+=1
    row['h17']=base;row['chosen']=ch
    r['changed']+=int(ch!=row['q'])
    return ch
kv=p.kv;decision=p.decision
def probe32(native,block,kw,recent):
    assert not kw['store_kv']
    layers=kw['past_key_values'].layers
    assert len(layers)==len(recent)
    saved=[]
    try:
        for l,pair in zip(layers,recent):
            for dst,v in zip((l.keys,l.values),pair):
                tail=dst[:,:,-32:]
                assert tail.shape==v.shape and v.shape[2]==32
                saved.append((tail,tail.clone()))
                tail.copy_(v)
        return native(block,**kw).logits
    finally:
        for tail,v in saved:tail.copy_(v)
def record(take,args,check,start,step,n,run):
    hidden,ids,prob=args[1:4]
    b=start-n
    q=p.ids_where(take)
    h=p.ids_where(hidden)
    assert q and set(q)<=set(h)
    t=ids[0,h].tolist()
    pr=prob[0,h].tolist()
    ch=q
    row=dict(block=b,step=step+1,hidden=h,tokens=t,probs=pr,q=q)
    run['passes']+=1
    if run["name"]=="h17" and b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02:
        u,v,_=check()
        pp=v[0,h].tolist()
        assert all(math.isfinite(x) for x in pp)
        j=min(range(len(h)),key=lambda k:(-pp[k],h[k]!=q[0],h[k]))
        margin=pp[j]-max(x for k,x in enumerate(pp) if k!=j)
        run['checks']+=1
        if h[j]!=q[0]:
            run['proposed']+=1
            if margin>=.01:
                ch=[h[j]]

        row.update(local=h[j],local_tokens=u[0,h].tolist(),local_probs=pp,margin=margin)
    row['chosen']=ch
    ch=update(row,run)
    if run['passes']==1:run['first']=row
    run['trace'].write(json.dumps(row,separators=(',',':'))+'\n')
    for k in ch:
        pos=b+k
        assert pos>=0 and pos not in run['tokens_by_pos']
        run['tokens_by_pos'][pos]=t[h.index(k)]
    if q==ch:return take
    z=torch.zeros_like(take)
    z[0,ch]=True
    return z
@torch.inference_mode()
def replay(model,tok,gen,c,policy,qmodule,params,source,branch=None):
    prompt=source
    prompt_ids=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    n=prompt_ids.shape[1]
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
            mirror=False
        start=int(kw["position_ids"][0,0])
        if start!=active_start:
            active_start,step=start,-1
        if kw["store_kv"]:
            if c["mode"]=="bf16":return native(block,**kw)
            if obs:
                result=obs(block,**kw)
                # The independent exact mirror replaces this archive diagnostic buffer.
                if branch["name"]=="h17":branch["recent"]=[tuple(v[:,:,-32:].clone() for v in x[-1]) for x in obs.raw]
                for chunks in obs.raw: chunks.clear()
            elif quant_cache is not None:
                result=native(block,**dict(kw,past_key_values=quant_cache))
                for i,l in enumerate(quant_cache.layers):
                    cache.update(l.keys[:,:,start:],l.values[:,:,start:],i)
            else:
                result=native(block,**kw)
            if not obs and branch["name"]=="h17":
                branch["recent"]=[(l.keys[:,:,-32:].clone(),l.values[:,:,-32:].clone()) for l in cache.layers]
            quant_cache=None
            return result
        step+=1
        if branch and (start,step)==(branch["start"],branch["step"]):
            assert block[0].tolist()==branch["state"]
        if c["mode"]=="bf16":return native(block,**kw)
        if not obs and quant_cache is None and start:
            quant_cache=kv.quantized_cache(model,native,block,kw,policy)
        qkw=dict(kw,past_key_values=quant_cache if quant_cache is not None else cache)
        result=native(block,**qkw)
        def check_bf():
            bf=probe32(native,block,qkw,branch["recent"])
            return decision(diagnostic,bf,block,mask,step)
        latest=check_bf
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
        res=model.block_diffusion_generate(input_ids=prompt_ids,max_new_tokens=branch['limit'],block_length=32,
                temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        generator._select_transfer_index=select
        model.forward=native
        for h in hooks: h.remove()
    tokens=res.sequences[0,n:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    tokens=tokens[:next((j for j,t in enumerate(tokens) if t in stops),len(tokens))]
    assert all(branch["tokens_by_pos"].get(i)==t for i,t in enumerate(tokens))
    return dict(token_ids=tokens,length=len(tokens),nfe=int(res.nfe),eos=len(tokens)<res.sequences.shape[1]-n)


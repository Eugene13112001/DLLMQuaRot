"""Frozen-state tests. No generation here. BF caches rebuilt on identical token IDs."""
import torch
from contextlib import ExitStack
from worker import rebuild,disk

def tensors(rt,a):
    count=(a['true_prompt_length']+24576+31)//32
    pos=torch.arange(count*32,device='cuda')[None]
    att=rt.g.build_block_diffusion_attention_mask(count,32,'cuda',batch_size=1)
    ids=torch.tensor([a['prompt_ids']+a['prefix_ids']+a['block_ids']],device='cuda')
    return att,pos,ids

def unpack(y):
    return y[0] if isinstance(y,tuple) else y

def parts(layer):
    z=layer.self_attn
    return dict(q=z.q_proj,k=z.k_proj,v=z.v_proj,attention=z,mlp=layer.mlp,residual=layer)

def measure(rt,a,root):
    att,pos,ids=tensors(rt,a)
    m=rt.m
    j=a['index']
    s=a['position_start']
    block=ids[:,s:]
    digits=[15+a['target_digit'],15+a['alt']]
    assert digits[0]!=digits[1]
    ops=a['operands']
    old=[i for group in a['hits'] for i in group]
    layers=m.model.layers
    def score(y):
        z=y[0,j].float()
        p=z.softmax(-1)
        top=p.argmax().item()
        return dict(top=top,pmax=p[top].item(),margin=(z[digits[0]]-z[digits[1]]).item(),
                    probs=p[digits].tolist(),logits=z[digits].tolist())
    def evaluate(x,kw):
        return score(m.forward(x,**kw).logits)
    def capture(kw):
        saved={}
        def hook(name,y):
            saved[name]=unpack(y).detach().clone()
            assert saved[name].shape[:2]==(1,32)
        with ExitStack() as stack:
            for i,l in enumerate(layers):
                for name,module in parts(l).items():
                    stack.callback(module.register_forward_hook(lambda m,x,y,key=(i,name):hook(key,y)).remove)
            y=m.forward(block,**kw).logits
        ts,ps=rt.g.sample_with_temperature_topk_topp(y,temperature=0.,top_k=0,top_p=1.)
        h,t,p,c,w=a['original']
        tok=ts[0,h].tolist()
        prob=ps[0,h].tolist()
        lens=m.model.norm(torch.stack([saved[i,'residual'][0,j] for i in range(len(layers))]))
        d=lens.float()@m.lm_head.weight[digits].float().T
        return saved,dict(**score(y),tokens=tok,confidence=prob,exact_tokens=t==tok,
             exact_probs=p==prob,max_diff=max(abs(x-v) for x,v in zip(p,prob)),lens=d.tolist())
    def timeline(kw):
        rows=[]
        for t in range(a['step'],max(a['times'])+2):
            x=torch.tensor([[v if u<t and k!=j else a['mask_id'] for k,(u,v) in enumerate(zip(a['times'],a['ids']))]],device='cuda')
            y,pairs=rt.kv.initial_qk(m,m.forward,x,kw)
            heads=[]
            for i,(q,k) in enumerate(pairs):
                past=kw['past_key_values'].layers[i]
                w=rt.kv.logits(q[:,:,j:j+1],torch.cat((past.keys,k),2)).softmax(-1)[0,:,0,:]
                assert w.shape==(32,s+32)
                heads.append(torch.cat([w[:,[s+o for o in ops]],w[:,old],w[:,s:],w[:,:s].sum(1,keepdim=True)],1))
            rows.append(dict(step=t,block=x[0].tolist(),**score(y),heads=torch.stack(heads).tolist()))
        return rows
    out=dict(id=a['id'],uid=a['uid'],mode=a['mode'],digits=digits,ops=ops,old=old,reference=a['original'])
    quant,raw,qkw=rebuild(rt,a,a['mode'],att,pos,ids,root)
    bf,_,bkw=rebuild(rt,a,'B',att,pos,ids,root)
    qact,out['quant']=capture(qkw)
    bact,out['bf']=capture(bkw)
    out['replayed_digit']=out['quant']['top']==a['ids'][j]
    out['timeline']={}
    out['operand_tests']={}
    for mode,kw in [('quant',qkw),('bf',bkw)]:
        out['timeline'][mode]=timeline(kw)
        variants={}
        for subset in [[i] for i in ops]+[ops]:
            for expose in [False,True]:
                x=block.clone()
                for k in subset:x[0,k]=a['ids'][k] if expose else a['mask_id']
                variants[('show_' if expose else 'hide_')+','.join(map(str,subset))]=evaluate(x,kw)
        out['operand_tests'][mode]=variants
    out['layer_tests']=[]
    for i,l in enumerate(layers):
        if i%4==0:disk(root)
        row=dict(layer=i,delta={},patch={})
        for name,module in parts(l).items():
            ref=bact[i,name]
            x=qact[i,name][0,j].float()
            y=ref[0,j].float()
            row['delta'][name]=dict(distance=(x-y).norm().item(),cos=torch.nn.functional.cosine_similarity(x,y,dim=0).item())
            def substitute(m,args,z):
                return (ref,*z[1:]) if isinstance(z,tuple) else ref
            handle=module.register_forward_hook(substitute)
            try:row['patch'][name]=evaluate(block,qkw)
            finally:handle.remove()
        for key in ['keys','values']:
            cache=quant.layers[i]
            prior=getattr(cache,key)
            setattr(cache,key,getattr(bf.layers[i],key))
            try:row['patch']['prefix_'+key]=evaluate(block,qkw)
            finally:setattr(cache,key,prior)
        out['layer_tests'].append(row)
    out['restored']=evaluate(block,qkw)
    assert quant.get_seq_length()==bf.get_seq_length()==s
    assert out['restored']['logits']==out['quant']['logits']
    del qact,bact,qkw,bkw,quant,bf,raw,_
    if old:
        # Keep all positions fixed. Rebuild the entire prefix for each perturbation.
        out['prefix_tests']={}
        for label in ('mask','replace','placebo'):
            x=ids.clone()
            for group in a['hits']:
                if label=='mask':x[0,group]=a['mask_id']
                else:
                    k=group[min(a['j'],len(group)-1)]
                    value=digits[0] if a['role']=='E' else digits[1]
                    if label=='placebo':
                        value=next(v for v in range(15,25) if v not in (value,int(ids[0,k])))
                    x[0,k]=value
            for mode in (a['mode'],'B'):
                eff,raw,kw=rebuild(rt,a,mode,att,pos,x,root)
                out['prefix_tests'][mode+'_'+label]=evaluate(block,kw)
                del eff,raw,kw
    return out

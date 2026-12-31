"""Single intervention with a common native quantized continuation."""
from contextlib import ExitStack
from types import SimpleNamespace
import torch
from worker import rebuild,disk
from probe168 import tensors

def rollout(rt,a,arm,root,trace,smoke=False):
    att,pos,ids=tensors(rt,a)
    s=a['position_start']
    n=a['true_prompt_length']
    j=a['index']
    mask=a['mask_id']
    limit=n+24576
    builder=rt
    if a['mode']=='Q':
        # Retain exactly the observer used by H162 during prefill. Its scale
        # anchor is persistent across store operations, unlike its raw log.
        obs=rt.qm.Observer(rt.m,rt.params,n,set())
        builder=SimpleNamespace(**dict(vars(rt),qm=SimpleNamespace(Observer=lambda *args:obs)))
    eff,raw,kw=rebuild(builder,a,a['mode'],att,pos,ids,root)
    seq=a['prefix_ids'].copy()
    block=ids[:,s:].clone()
    g,m=rt.g,rt.m
    transfer=g.get_num_transfer_tokens(32,32)
    stops=m.config.eos_token_id
    stops=set(stops if isinstance(stops,list) else [stops])|{151643,151645}
    delayed=arm in 'BD'
    hold=delayed
    change=None
    nfe=0
    while s<limit:
        disk(root)
        for step in range(34):
            masked=block==mask
            if not masked.any():break
            y=m.forward(block,**kw).logits
            t,p=g.sample_with_temperature_topk_topp(y,temperature=0.,top_k=0,top_p=1.)
            t=torch.where(masked,t,block)
            eligible=masked.clone()
            action='native'
            if nfe==0:
                # Co-commits remain identical even if the source used a different order policy.
                take=torch.zeros_like(masked)
                take[0,a['original'][3]]=True
                if delayed:take[0,j]=False
                action='withhold' if delayed else 'immediate'
            elif hold and all(int(block[0,k])!=mask for k in a['operands']):
                take=torch.zeros_like(masked)
                take[0,j]=True
                hold=False
                action='release'
            else:
                if hold:eligible[0,j]=False
                assert eligible.any()
                take=g._select_transfer_index('low_confidence_dynamic',eligible,t,p,transfer,
                         min(step,31),.9,.35,force_accept=step>=31)
            h=masked[0].nonzero().flatten().tolist()
            c=take[0].nonzero().flatten().tolist()
            assert c or (nfe==0 and delayed)
            w=t[0,c].tolist() if nfe else [a['ids'][k] for k in c]
            if action in ('immediate','release'):
                proposed=int(t[0,j])
                written={'A':a['ids'][j],'B':proposed,'C':a['target_digit']+15,'D':a['ids'][j]}[arm]
                w[c.index(j)]=written
                change=dict(step=step,proposed=proposed,written=written,
                            operand_ids=block[0,a['operands']].tolist(),prob=float(p[0,j]))
            trace(dict(block=s-n,step=step,action=action,hidden=h,tokens=t[0,h].tolist(),
                       probs=p[0,h].tolist(),chosen=c,written=w))
            if c:block[0,c]=torch.tensor(w,device='cuda')
            nfe+=1
        assert not (block==mask).any() and not hold and change is not None
        values=block[0].tolist()[:limit-s]
        eos=next((k for k,x in enumerate(values) if x in stops),None)
        seq.extend(values[:eos])
        if eos is not None or s+32>=limit or (smoke and s>a['position_start']):break
        if a['mode']=='Q':
            for chunks in obs.raw:chunks.clear()
            with ExitStack() as stack:
                for i,l in enumerate(m.model.layers):
                    stack.callback(l.self_attn.k_norm.register_forward_hook(obs.capture(i)).remove)
                obs(block,**dict(kw,store_kv=True))
        else:
            m.forward(block,**dict(kw,store_kv=True))
            for i,l in enumerate(eff.layers):
                raw.update(l.keys[:,:,s:],l.values[:,:,s:],i)
        s+=32
        assert raw.get_seq_length()==s
        block=torch.full((1,32),mask,dtype=torch.long,device='cuda')
        kw=dict(position_ids=pos[:,s:s+32],attention_mask=att[:,s:s+32,:s+32],
                past_key_values=raw,use_cache=True,store_kv=False)
        if a['mode']=='K':
            del eff
            eff=rt.kv.quantized_cache(m,m.forward,block,kw,rt.policy)
            kw['past_key_values']=eff
    assert len(seq)<=24576
    return dict(token_ids=seq,eos=eos is not None,nfe=nfe,change=change,length=len(seq))

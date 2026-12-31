"""H180 joint read-time interventions. No free continuations or dense attention dumps."""
import copy
from contextlib import ExitStack
import torch
from worker import rebuild,disk

def splice(caches,old,recent):
    # All tensors are in runtime attention coordinates, after RoPE.
    if old==recent and old[0]==old[1]:return caches[old[0]]
    out=copy.copy(caches['Z'])
    out.layers=[]
    for i,base in enumerate(caches['Z'].layers):
        layer=copy.copy(base)
        for k,name in enumerate(('keys','values')):
            a=getattr(caches[old[k]].layers[i],name)
            b=getattr(caches[recent[k]].layers[i],name)
            assert a.shape==b.shape==getattr(base,name).shape and a.dtype==b.dtype
            setattr(layer,name,a if old[k]==recent[k] else torch.cat((a[:,:,:-32],b[:,:,-32:]),2))
        out.layers.append(layer)
    return out

def errors(caches):
    rows=[]
    for layer in range(len(caches['Z'].layers)):
        for age in (slice(None,-32),slice(-32,None)):
            for name in ('keys','values'):
                x,y,z=[getattr(caches[k].layers[layer],name)[:,:,age].float() for k in 'XYZ']
                u,v=x-y,y-z
                rows.append(torch.stack([u.norm(),v.norm(),(x-z).norm(),(u*v).sum(),z.norm()]))
    return torch.stack(rows).reshape(-1,2,2,5).tolist()

def forward(rt,x,kw,h):
    signals={}
    def hook(k,y):
        if isinstance(y,tuple):y=y[0]
        signals[k]=y[0,h].float()
    with ExitStack() as stack:
        for i,l in enumerate(rt.m.model.layers):
            for j,module in enumerate((l.self_attn,l)):
                stack.callback(module.register_forward_hook(lambda m,a,y,k=(i,j):hook(k,y)).remove)
        y=rt.m.forward(x,**kw).logits
    t,p=rt.g.sample_with_temperature_topk_topp(y,temperature=0.,top_k=0,top_p=1.)
    states=torch.stack([signals[i,j] for i in range(len(rt.m.model.layers)) for j in range(2)])
    return y[0,h].float(),states.reshape(-1,2,len(h),states.shape[-1]),t[0,h].tolist(),p[0,h].tolist()

def compare(ref,cur,h,eps):
    z0,a0,t0,p0=ref
    z,a,t,p=cur
    # FP32 decision geometry separately from native (rounded) sampling.
    delta=z-z0
    span=delta.amax(-1)-delta.amin(-1)
    lp0=z0.log_softmax(-1)
    lp=z.log_softmax(-1)
    base,ids0=lp0.topk(2,-1)
    top,ids=lp.topk(2,-1)
    r=torch.arange(len(h),device=z.device)
    i=int(base[:,0].argmax())
    j=int(top[:,0].argmax())
    native_i=p0.index(max(p0))
    native_j=p.index(max(p))
    orig=ids0[:,0]
    A=lp[r,orig]
    B=torch.where(orig==ids[:,0],top[:,1],top[:,0])
    C=top[:,0].masked_fill(r==i,-torch.inf).max()
    # H179 reachability including ties near the measured boundary.
    caps=[]
    for e in [*eps,span]:
        rad=torch.zeros_like(span)+e
        cutoff=base[:,0]-rad
        # logsumexp avoids underflow for very large radii
        den=torch.minimum(lp0,cutoff[:,None]).logsumexp(-1)
        low=cutoff-den
        upper=base[:,0]+rad-torch.logaddexp(base[:,0]+rad,torch.log(-torch.expm1(base[:,0])))
        upper2=base[i,1]+rad[i]-torch.logaddexp(base[i,1]+rad[i],torch.log(-torch.expm1(base[i,1])))
        other=r!=i
        reach=[upper[other].max()-low[i],upper2-low[other].max(),upper[other].max()-low[i]]
        margin=rad[i]-(base[i,0]-base[i,1])
        slacks=torch.stack([reach[0],torch.minimum(margin,reach[1]),torch.minimum(margin,reach[2])])
        caps.append(dict(sum_min=den.exp().tolist(),log_lower=low.tolist(),slack_01_10_11=slacks.tolist()))
    tp=2*int(ids[i,0]!=orig[i])+int(i!=j)
    tie=lambda v: bool(v.topk(2).values.diff().abs().item()<=1e-6)
    return dict(native_tokens=t,native_probs=p,native_pos=h[native_j],
        native_tp=2*int(t[native_i]!=t0[native_i])+int(native_i!=native_j),
        native_position_tie=p.count(max(p))>1,above_09=[h[k] for k,v in enumerate(p) if v>.9],
        fp32_pos=h[j],fp32_tp=tp,top2_ids=ids.tolist(),top2_p=top.exp().tolist(),
        top2_logits=z.gather(1,ids).tolist(),bf_tokens_p=A.exp().tolist(),current_tokens_in_bf=lp0[r,ids[:,0]].exp().tolist(),
        token_ties=((top[:,0]-top[:,1]).abs()<=1e-6).tolist(),position_tie=tie(top[:,0]),
        log_ABC=[float(A[i]),float(B[i]),float(C)],span=span.tolist(),bounds=caps,
        measured_violation=bool(tp and caps[-1]['slack_01_10_11'][tp-1]<-1e-5),
        layer_delta=(a-a0).norm(dim=-1).tolist(),layer_norm=a.norm(dim=-1).tolist())

def run(rt,a,root,grid,eps):
    device=rt.device
    n=a['true_prompt_length']
    s=a['position_start']
    count=(n+24576+31)//32
    pos=torch.arange(count*32,device=device)[None]
    att=rt.g.build_block_diffusion_attention_mask(count,32,device,batch_size=1)
    ids=torch.tensor([a['prompt_ids']+a['prefix_ids']+a['block_ids']],device=device)
    x=ids[:,s:]
    h=a['hidden']
    z,_,kw=rebuild(rt,a,'B',att,pos,ids,root)
    ref=forward(rt,x,kw,h)
    rows={'BF_ZZ_ZZ':compare(ref,ref,h,eps)}
    checks={}
    def validate(label,t,p):
        expected=a[label+'probs']
        checks[label+'tokens']=t==a[label+'tokens']
        checks[label+'probabilities']=p==expected
        checks[label+'position']=p.index(max(p))==expected.index(max(expected))
    validate('bf_',*ref[2:])
    diag={}
    for mode in [a['mode'],'K' if a['mode']=='Q' else 'Q']:
        disk(root)
        X,Y,kwq=rebuild(rt,a,mode,att,pos,ids,root)
        caches={'X':X,'Y':Y,'Z':z}
        assert X is not Y
        diag[mode]=errors(caches)
        for g,old,last in grid:
            if g!=mode:continue
            disk(root)
            active=splice(caches,old,last)
            assert active.get_seq_length()==s
            cur=forward(rt,x,dict(kwq,past_key_values=active),h)
            assert active.get_seq_length()==s
            if g==a['mode'] and old==last=='XX':validate('',*cur[2:])
            rows['_'.join([g,old,last])]=compare(ref,cur,h,eps)
            del active,cur
        del caches,X,Y,kwq
    assert len(rows)==19 and len(checks)==6
    return dict(checks=checks,status='PASS' if all(checks.values()) else 'REVIEW',
        old_prompt=min(n,s-32),recent_prompt=max(0,n-s+32),prefix_length=s,
        kv=diag,rows=rows,hidden=h,epsilon=eps+['measured'])

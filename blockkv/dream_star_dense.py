"""Dense SGAT and TAC. Reconstruction assumptions are saved alongside the calibration."""
import hashlib
import json
import sys

import torch
from torch import nn
from torch.nn import functional as F
from blockkv.dream_star_quant import fit_tac, projections, q4


def install_attention(quant):
    """Quantize attention operands transiently, leaving the persistent cache BF16."""
    first=quant.model.layers[0].self_attn
    backend=sys.modules[type(first).__module__]
    original=backend.eager_attention_forward
    targets={layer.self_attn for layer in quant.model.layers}
    enabled=[True]
    def attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kw):
        if module not in targets or not enabled[0]:
            return original(module,query,key,value,attention_mask,scaling,dropout,**kw)
        if dropout:
            raise ValueError("Expected inference attention")
        def q(x):
            return q4(x.float()).to(x)
        k=backend.repeat_kv(q(key),module.num_key_value_groups)
        v=backend.repeat_kv(q(value),module.num_key_value_groups)
        scores=(q(query) @ k.transpose(-2,-1))*scaling
        if attention_mask is not None:
            scores=scores+attention_mask[...,:k.shape[-2]]
        weights=q(scores.float().softmax(-1)).to(query)
        return (weights @ v).transpose(1,2).contiguous(),weights
    quant.config._attn_implementation="eager"
    backend.eager_attention_forward=attention
    return enabled


def gate(x, mask):
    specific = max(1, x.shape[-1] // 32)
    shared, masked, revealed = x.split([x.shape[-1]-2*specific, specific, specific], -1)
    return torch.cat((shared, masked*mask[...,None], revealed*(~mask[...,None])), -1)


class DenseProjection(nn.Module):
    def __init__(self, layer, basis, state):
        super().__init__()
        self.register_buffer("basis", basis.to(layer.weight))
        self.register_buffer("weight", q4(layer.weight.float() @ basis.float()).to(layer.weight))
        self.bias = layer.bias
        self.state = state
        self.register_buffer("matrix", None)
        self.register_buffer("shift", None)
        self.reference_weight = None

    def forward(self, x):
        if self.matrix is not None:
            z = x.float().unflatten(-1, (-1,16))
            x = (torch.einsum("...gi,gji->...gj",z,self.matrix)+self.shift).flatten(-2).to(x)
        h = gate(x @ self.basis,self.state[0])
        if self.reference_weight is not None:
            return F.linear(h, self.reference_weight, self.bias)
        return F.linear(q4(h.float()).to(x), self.weight,self.bias)


def fit(weight, examples, masks, seed):
    device = weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    w = weight.detach().float()
    d = w.shape[1]
    p = nn.Parameter(torch.linalg.qr(torch.randn(d,d,device=device,generator=rng)).Q.contiguous())
    opt = torch.optim.AdamW([p],lr=.001)
    for epoch in range(15):
        order = torch.randperm(len(examples),generator=rng,device=device).tolist()
        for start in range(0,len(order),4):
            ix = order[start:start+4]
            x = torch.cat([examples[i] for i in ix]).to(device).float()
            m = torch.cat([masks[i] for i in ix]).to(device)
            target = F.linear(x,w)
            y = F.linear(q4(gate(x @ p,m)),q4(w @ p))
            loss = (y-target).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SGAT loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                q,r = torch.linalg.qr(p)
                p.copy_(q*torch.where(r.diagonal()<0,-1.,1.))
    return p.detach()


def calibration_states(rows,tok,mask):
    # Teacher-revealed, randomized order without replacement. Retain every state
    # (including the fully revealed one) and every token of each current block.
    rng=torch.Generator().manual_seed(20261201)
    examples=[]
    for row in rows:
        ids=torch.tensor(tok.encode(row["text"],add_special_tokens=False),dtype=torch.long)
        example=[]
        for start in range(0,len(ids),32):
            gold=ids[start:start+32]
            order=torch.randperm(len(gold),generator=rng)
            visible=ids[:start+len(gold)].clone()
            visible[start:]=mask
            example.append((start,visible.clone()))
            for i in order.tolist():
                visible[start+i]=gold[i]
                example.append((start,visible.clone()))
        if not example:
            raise ValueError("Empty WinoGrande segment")
        examples.append(example)
    return examples


@torch.no_grad()
def collect(model,module,examples):
    outputs=[]
    for example in examples:
        parts=[]
        for start,ids in example:
            def capture(_,args):
                parts.append(args[0][0,start:].detach().cpu())
            ids=ids.to(model.device)[None]
            pos=torch.arange(ids.shape[1],device=ids.device)
            hook=module.register_forward_pre_hook(capture)
            try:
                model(ids,position_ids=pos[None],attention_mask=(pos[:,None]//32>=pos[None,:]//32)[None,None],use_cache=False)
            finally:
                hook.remove()
        outputs.append(torch.cat(parts))
    return outputs


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def calibrate(bf,quant,tokenizer,directory):
    data=directory/"calibration_data.json"
    corpus_hash=digest(data)
    segments=json.loads(data.read_text(encoding="utf-8"))["data"]
    if len(segments)!=128:
        raise ValueError("Expected 128 WinoGrande segments")
    mask=bf.config.mask_token_id
    examples=calibration_states(segments,tokenizer,mask)
    masks=[torch.cat([ids[start:]==mask for start,ids in segment]) for segment in examples]
    state=[None]
    original=quant.forward
    def forward(input_ids,**kw):
        state[0]=input_ids.eq(mask)
        try:
            return original(input_ids,**kw)
        finally:
            state[0]=None
    quant.forward=forward
    refs={k:getattr(g,n) for k,g,n in projections(bf)}
    attention_enabled=install_attention(quant)
    layers={}
    hashes={}
    previous_input=None
    x=None
    for i,(k,g,n) in enumerate(projections(quant)):
        path=directory/(k+".pt")
        if not path.exists():
            print("Fitting dense SGAT",k,flush=True)
            # q/k/v and gate/up receive the same input within a decoder layer.
            family=("qkv" if n in ("q_proj","k_proj","v_proj") else
                    "gate_up" if n in ("gate_proj","up_proj") else n)
            input_key=(k.split(".")[0],family)
            if input_key!=previous_input:
                x=collect(bf,refs[k],examples)
                previous_input=input_key
            p=fit(refs[k].weight,x,masks,20261201+i)
            tmp=path.with_suffix(".tmp")
            torch.save(dict(p=p.cpu(),source=corpus_hash),tmp)
            tmp.replace(path)
            del p
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if saved["source"]!=corpus_hash:
            raise ValueError("Incompatible SGAT checkpoint")
        layer=DenseProjection(getattr(g,n),saved["p"].to(bf.device),state)
        setattr(g,n,layer)
        layers[k]=layer
        hashes[k]=digest(path)
    tac_path=directory/"tac.pt"
    if not tac_path.exists():
        targets={k:m for k,m in layers.items() if k.endswith("o_proj")}
        actual={k:torch.cat(collect(quant,m,examples[:64])) for k,m in targets.items()}
        for k,m in layers.items():
            m.reference_weight=(refs[k].weight.float() @ m.basis.float()).to(m.weight)
        attention_enabled[0]=False
        parameters={}
        for k,m in targets.items():
            reference=torch.cat(collect(quant,m,examples[:64]))
            parameters[k]=fit_tac(reference,actual.pop(k))
        for m in layers.values():
            m.reference_weight=None
        attention_enabled[0]=True
        tmp=tac_path.with_suffix(".tmp")
        torch.save(dict(hashes=hashes,parameters=parameters),tmp)
        tmp.replace(tac_path)
    tac=torch.load(tac_path,map_location="cpu",weights_only=True)
    if tac["hashes"]!=hashes:
        raise ValueError("TAC basis mismatch")
    for k,(matrix,shift) in tac["parameters"].items():
        layers[k].matrix=matrix.to(bf.device)
        layers[k].shift=shift.to(bf.device)
    manifest=directory/"calibration_manifest.json"
    tmp=manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(bases=hashes,tac=digest(tac_path),corpus=corpus_hash),sort_keys=True))
    tmp.replace(manifest)


"""Contract tests for dLLM-KVQ prefix QDQ and Dream-style native cache updates."""
import copy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from blockkv.dream_dllm_kvq import calibrate, keys, values
from blockkv.dream_dllm_kvq_aime import answer, run_item


class Cache:
    def __init__(self):
        self.layers = []

    def update(self,k,v,i,*args):
        if not self.layers:
            self.layers.append(SimpleNamespace(keys=k,values=v))
        else:
            layer=self.layers[i]
            layer.keys=torch.cat((layer.keys,k),2)
            layer.values=torch.cat((layer.values,v),2)
        return self.layers[i].keys,self.layers[i].values

    def get_seq_length(self):
        return self.layers[0].keys.shape[2] if self.layers else 0


class TinyDream(nn.Module):
    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=63,eos_token_id=62)

    def __init__(self):
        super().__init__()
        att=SimpleNamespace(q_norm=nn.Identity(),k_norm=nn.Identity(),rotary_fn=lambda q,k,*_: (q,k))
        self.model=SimpleNamespace(layers=[SimpleNamespace(self_attn=att)],rotary_emb=lambda *_:(None,None))
        self.embed=nn.Embedding(64,32)
        self.head=nn.Linear(32,64)

    def forward(self,block,past_key_values,store_kv,**kw):
        att=self.model.layers[0].self_attn
        x=self.embed(block)[:,:,None,:]
        q=att.q_norm(x).transpose(1,2)
        k=att.k_norm(x).transpose(1,2)
        v=k
        if store_kv:
            k,v=past_key_values.update(k,v,0)
        elif past_key_values.layers:
            layer=past_key_values.layers[0]
            k=torch.cat((layer.keys,k),2)
            v=torch.cat((layer.values,v),2)
        return SimpleNamespace(logits=self.head(((q@k.mT/32**.5).softmax(-1)@v)[:,0]))

    def block_diffusion_generate(self,input_ids,**opts):
        cache=Cache()
        pos=torch.arange(32)[None]
        self(input_ids,past_key_values=cache,store_kv=True,position_ids=pos)
        blocks=[input_ids]
        for j in (1,2):
            b=torch.full_like(input_ids,63)
            for count in (0,4,24,32):
                b[:,:count]=3
                self(b,past_key_values=cache,store_kv=count==32,position_ids=j*32+pos)
            blocks.append(b)
        return SimpleNamespace(nfe=9,sequences=torch.cat(blocks,1))


class Tok:
    eos_token_id=62
    def apply_chat_template(self,*args,**kw):
        return torch.ones(1,32,dtype=torch.long)
    def encode(self,*args,**kw):
        return [3]*64
    def __call__(self,*args,**kw):
        return SimpleNamespace(input_ids=self.apply_chat_template())
    def decode(self,*args,**kw):
        return r"</think>\boxed{123}"


def test_group_ranges_and_protected_keys():
    k=torch.arange(32.).reshape(1,1,32,1).expand(1,1,32,32).clone()
    k[:,:,31]=10000
    imp=torch.arange(32.)[None]
    out=keys(k,imp,("attention",1))
    assert torch.equal(out[:,:,31],k[:,:,31])
    assert out[:,:,:31].max()==30
    assert out[:,:,:31,0].unique().numel()==4
    assert torch.equal(values(torch.ones_like(k)),torch.ones_like(k))


@torch.inference_mode()
def test_native_pilot():
    torch.manual_seed(123)
    model=TinyDream()
    tok=Tok()
    examples=[dict(question="fixture",answer="fixture")]*2
    with patch("transformers.DynamicCache",Cache):
        fit=calibrate(model,tok,examples)
    assert fit["records_per_layer"]==4
    for trace in fit["traces"]:
        assert torch.tensor(trace["assignment"]).bincount().tolist()==[8]*4
    pair=SimpleNamespace()
    def capture(block,**kw):
        out=native(block,**kw)
        if kw["position_ids"][0,0]==32 and not kw["store_kv"]:
            fill=int(block.ne(63).sum())
            if fill in (4,24):
                hidden=block.clone()
                hidden[0,0]=63
                p=native(hidden,**kw).logits[0,0].softmax(-1)
                setattr(pair,"early_bf16" if fill==4 else "late_bf16",dict(top=int(p.argmax()),p=float(p[3])))
        return out
    native=model.forward
    model.forward=capture
    seq=model.block_diffusion_generate(tok().input_ids)
    model.forward=native
    probe=dict(offset=0,token=3,early_fill=4,late_fill=24,**vars(pair))
    for stage in ("early","late"):
        probe[stage+"_qumix"]=copy.copy(probe[stage+"_bf16"])
    ref=dict(prompt="fixture",token_ids=seq.sequences[0,32:].tolist(),probes=[probe])
    for mode in ("full","probe"):
        result=run_item(model,tok,fit["policy"],ref,mode)
        assert result["nfe"]==9 and result["gen_tokens"]==64
        assert result["extra_calls"]==(2 if mode=="full" else 5)
        assert answer(result["text"],True)==123
        assert len(result["probes"])==(0 if mode=="full" else 2)
    for mode in ("archive_bf16","archive_kvq"):
        result=run_item(model,tok,fit["policy"],ref,mode)
        assert result["nfe"]==9 and result["scoring_calls"]==2
        assert result["diagnostic_calls"]==8 and len(result["probes"])==4
        assert result["mirror_calls"]==(3 if mode=="archive_kvq" else 0)
        assert [b["status"] for b in result["blocks"]]==["paired","paired"]

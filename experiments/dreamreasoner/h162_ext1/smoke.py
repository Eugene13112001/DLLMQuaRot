"""CPU contract test using toy layers, real plan and temporary output only."""
import sys,torch,tempfile,zipfile,io,shutil,copy
from pathlib import Path
from types import SimpleNamespace as NS
from torch import nn
import numpy as np
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import worker as w
w.torch=torch
torch.set_num_threads(1)

class Cache:
    def __init__(self):self.layers=[]
    def get_seq_length(self):return self.layers[0].keys.size(2) if self.layers else 0
    def update(self,k,v,i):
        if i==len(self.layers):self.layers.append(NS(keys=k,values=v))
        else:
            l=self.layers[i]
            l.keys=torch.cat((l.keys,k),2)
            l.values=torch.cat((l.values,v),2)

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_norm=nn.Identity()
        self.o_proj=nn.Identity()
        self.v_proj=nn.Identity()
    def forward(self,x):
        self.k_norm(x)
        return self.o_proj(x),None

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn=Attention()
    def forward(self,x):return (self.self_attn(x)[0],)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=NS(layers=[Layer() for _ in range(36)])
    def forward(self,ids,past_key_values,store_kv,position_ids,attention_mask,use_cache):
        assert position_ids[0,0]==past_key_values.get_seq_length()
        x=(ids%8).to(torch.bfloat16).unsqueeze(-1).expand(-1,-1,4).clone()
        for i,l in enumerate(self.model.layers):
            x=l(x)[0]
            if store_kv:past_key_values.update(x[:,None].clone(),x[:,None]+2,i)
        return NS(logits=x)

class Observer:
    def __init__(self,m,*args):self.m=m;self.raw=Cache()
    def capture(self,i):return lambda *args:None
    def __call__(self,block,**kw):
        s=self.raw.get_seq_length()
        self.m(block,**kw)
        for i,l in enumerate(kw['past_key_values'].layers):
            self.raw.update(l.keys[:,:,s:].clone(),l.values[:,:,s:].clone(),i)
            l.keys[:,:,s:]+=1
    def exact_cache(self,cache):return self.raw

def quantized(m,f,first,kw,policy):
    s=kw['past_key_values'].get_seq_length()
    assert first[0,max(0,policy-s):].eq(151669).all()
    result=copy.deepcopy(kw['past_key_values'])
    for l in result.layers:l.values-=2
    return result

def sample(x,**kw):return x[:,:,0].long(),torch.arange(32)[None].float()/32


import analysis,gzip,json
def logits(q,k):return torch.einsum('bhid,bhjd->bhij',q.float(),k.float().repeat_interleave(32,1))/2
def initial(m,fn,block,kw):
    pairs=[]
    for j,l in enumerate(m.model.layers):
        z=l.self_attn;kv=kw['past_key_values'].layers[j]
        v=z.v_proj(torch.ones(1,32,4,dtype=torch.bfloat16))
        q=torch.ones(1,32,32,4,dtype=torch.bfloat16)/16
        k=torch.ones(1,1,32,4,dtype=torch.bfloat16)
        weights=logits(q,torch.cat([kv.keys,k],2)).softmax(-1)
        result=weights@torch.cat([kv.values,v[:,None]],2).float()
        z.o_proj(result.transpose(1,2).reshape(1,32,-1))
        pairs.append((q,k))
    return torch.zeros(1,32,1),pairs

def test(root):
    root=Path(root);(root/'input').mkdir();(root/'results').mkdir()
    try:w.disk(root,1<<60)
    except SystemExit as exc:assert exc.code==75
    else:raise AssertionError
    w.disk=lambda *args:None
    g=NS(DynamicCache=Cache,build_block_diffusion_attention_mask=lambda *a,**kw:torch.ones(1,128,128,dtype=torch.bool),
      sample_with_temperature_topk_topp=sample)
    rt=NS(m=Model(),g=g,qm=NS(Observer=Observer),params=None,policy=64,device='cpu',env=dict(pilot_sha='dummy',gpu='cpu'),
       kv=NS(quantized_cache=quantized,logits=logits,initial_qk=initial))
    jobs=[];records=[]
    for mode in 'QK':
        a=dict(job=mode,mode=mode,uid='toy',mask_id=151669,prompt_ids=[1]*64,true_prompt_length=64,prefill=64,prefix_ids=[2]*32,block_ids=[151669]*32,
          position_start=96,hidden=list(range(32)),tokens=[0]*32,probs=[i/32 for i in range(32)])
        jobs.append(a)
        w.publish(rt,a,root)
        data=root/'results'/mode
        doc=w.validate(data,a,'dummy')
        assert doc['status']=='PASS'
        with gzip.open(data/'attention.npy.gz') as f:
            y=np.load(f,allow_pickle=False)
            assert y.shape==(36,32,32,128)
            prob=(y.astype('<u4')<<16).view('<f4')
            assert np.max(abs(prob.sum(-1)-1))<.005
        for arm in 'ABO':
            records.append(dict(job=mode,id=int(mode=='Q'),arm=arm,first='right' if arm=='B' else 'left',kind='Pure',uid='toy',mode=mode,
              L=1,R=3,B=3,family='operand' if arm=='O' else 'fork',early=1,change=0,dependent=1,prior=4,post='5',truth=5,delta=1,
              pick=True,conflict=True,primary=True,strict=True,no_follow=True,tokens=a['tokens'],probs=a['probs']))
    for k,data in [('jobs',jobs),('records',records)]:
        with gzip.open(root/'input'/(k+'.jsonl.gz'),'wb') as f:
            for a in data:f.write(json.dumps(a).encode()+b'\n')
    (root/'COLLECTED').write_text('2')
    usage=shutil.disk_usage
    try:
        shutil.disk_usage=lambda p:NS(free=100<<30)
        analysis.finish(root,False)
    finally:shutil.disk_usage=usage
    assert (root/'FINISHED').exists()
    (root/'results'/'K'/'attention.npy.gz').write_bytes(b'broken')
    try:w.validate(root/'results'/'K',jobs[-1],'dummy')
    except AssertionError:pass
    else:raise AssertionError('corruption')
    print('H162 CPU toy OK')
with tempfile.TemporaryDirectory() as d:test(d)

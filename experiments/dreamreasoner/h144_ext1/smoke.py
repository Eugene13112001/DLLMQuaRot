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
        self.model=NS(layers=[Layer(),Layer()])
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

def test(root):
    dl=Path.home()/'Downloads'
    with zipfile.ZipFile(dl/'H144_Pilot_ext1.pyz') as z:
        with zipfile.ZipFile(io.BytesIO(z.read('H144_Pilot64.zip'))) as g:g.extractall(root/'input')
        for n in ('__main__.py','queue.sh','FORMAT.md','worker.py'):z.extract(n,root)
    (root/'package.sha256').write_text('toy')
    (root/'results').mkdir()
    try:w.disk(root,1<<60)
    except SystemExit as exc:assert exc.code==75
    else:raise AssertionError
    w.disk=lambda *args:None
    rt=NS(m=Model(),g=NS(DynamicCache=Cache,sample_with_temperature_topk_topp=sample,
           build_block_diffusion_attention_mask=lambda *a,**kw:torch.ones(1,1,1).expand(1,32000,32000)),
           kv=NS(quantized_cache=quantized),qm=NS(Observer=Observer),params=None,env=dict(pilot_sha='toy'),device='cpu')
    data=w.groups(root)
    for j,(h,rows) in enumerate(data.items()):
        anchors={}
        rt.policy=len(rows[0]['prompt_ids'])
        for a in rows:
            a['anchor']['layers']=[0,1]
            x=np.broadcast_to((np.array(a['block_ids'])%8)[:,None],(32,4))
            y=(x.astype('<f4').view('<u4')>>16).astype('<u2')
            anchors[a['pilot_id']]=np.stack([y[a['anchor']['positions']]]*2)
            t=[a['mask_id']%8]*len(a['hidden'])
            for k in ('q','bf'):
                a[k+'_tokens']=t
                a[k+'_probs']=[v/32 for v in a['hidden']]
                a[k+'pos']=a['hidden'][-1]
        if not j:anchors[rows[0]['pilot_id']][0,0,0]^=1
        doc,x,rep=w.replay(rt,rows,anchors,root)
        assert not rep and doc['status']==('PASS' if j else 'REVIEW')
        assert doc['refs'][0]['hidden_diffs']==int(not j)
        assert (x['Q_keys_sq'][...,1]==4).all() and (x['K_values_sq'][...,1]==16).all()
        assert (x['K_keys_sq'][...,1]==0).all() and (x['Q_values_sq'][...,1]==0).all()
        w.save_job(root,doc,x,rep)
        if j==3:assert len(w.existing(root,data))==4
    docs=w.existing(root,data)
    assert len(docs)==59
    w.summary(root,docs,len(data))
    w.finish(root,docs)
    with zipfile.ZipFile(root/'h144_full.zip') as z:assert sum(n.endswith('tensors.npz') for n in z.namelist())==59
    (root/'results'/h/'state.json').write_text('broken')
    try:w.existing(root,data)
    except AssertionError as e:assert 'damaged job' in str(e)
    else:raise AssertionError
    print('CPU TOY PASS, 59 contexts, 64 checks including one deliberately damaged vector, corruption detected')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:test(Path(d))

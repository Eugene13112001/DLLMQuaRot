"""Exercise rollout decisions on all H168 first blocks with a synthetic CPU model."""
from pathlib import Path
import sys,gzip,json,types
import torch
from types import SimpleNamespace as NS
D=Path(__file__).parent.resolve()
sys.path.insert(0,str(D.parent/'h162_ext1'))
sys.path.insert(0,str(D))
import branch
def test():
    # Keep production code unmodified. Substitute CPU allocation in a test-only module.
    mod=types.ModuleType('simulation')
    exec(compile((D/'branch.py').read_text().replace("device='cuda'","device='cpu'"),'branch.py','exec'),vars(mod))
    mod.disk=lambda _:None
    mod.tensors=lambda rt,a:(torch.zeros(1,1,1),torch.arange(32)[None],torch.tensor([[0]*a['position_start']+a['block_ids']]))
    def rebuild(rt,a,*args):
        state=NS(s=a['position_start'],layers=[],get_seq_length=lambda:state.s)
        return state,state,dict(past_key_values=state)
    mod.rebuild=rebuild
    def forward(x,**kw):
        if kw.get('store_kv'):kw['past_key_values'].s+=32
        return NS(logits=x)
    def sample(x,**kwargs):
        cand=torch.full_like(x,151645) if (x==151669).all() else torch.full_like(x,22)
        return cand,torch.ones_like(x).float()
    def observer(*args):
        def obs(x,**kw):return forward(x,**kw)
        obs.raw=[]
        return obs
    rt=NS(m=NS(forward=forward,config=NS(eos_token_id=151645),model=NS(layers=[])),
          qm=NS(Observer=observer),params=[],policy=[],kv=NS(quantized_cache=lambda m,f,x,kw,p:kw['past_key_values']),
          g=NS(get_num_transfer_tokens=lambda *x:None,sample_with_temperature_topk_topp=sample,
               _select_transfer_index=lambda name,h,*args,**kw:h))
    jobs=json.load(gzip.open(D.parents[2]/'out/h168_offline/jobs.json.gz'))
    for a in jobs:
        if not a['original']:a['original']=[None]*3+[[i for i,t in enumerate(a['times']) if t==a['step']]]
        for arm in 'ABCD':
            trace=[]
            res=mod.rollout(rt,a,arm,D,trace.append)
            j=a['index']
            assert res['token_ids'][:len(a['prefix_ids'])]==a['prefix_ids']
            assert res['eos'] and res['nfe']==len(trace)
            assert res['change']['written']==dict(A=a['ids'][j],B=22,C=a['target_digit']+15,D=a['ids'][j])[arm]
            assert (j in trace[0]['chosen'])==(arm in 'AC')
            if arm in 'BD':assert 151669 not in res['change']['operand_ids']
            assert sum(j in r['chosen'] for r in trace if r['block']==len(a['prefix_ids']))==1
    print('CPU OK',len(jobs)*4,'simulated trajectories')
if __name__=='__main__':test()

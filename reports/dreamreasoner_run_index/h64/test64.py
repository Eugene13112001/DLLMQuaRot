from watch64 import run
from pathlib import Path
import tempfile,sys,torch,io
from read64 import load
G=2**30
assert run([sys.executable,'-c','raise SystemExit(4)'],lambda:19*G)==75
it=iter([22,22,19])
assert run([sys.executable,'-c','import time;time.sleep(20)'],lambda:next(it)*G)==75
assert run([sys.executable,'-c','pass'],lambda:21*G)==0
with tempfile.TemporaryDirectory() as td:
 sys.argv=['test',td,td,td]
 src=Path('pilot64.py').read_text()
 exec(src.split('guard()\ndef attach')[0].rsplit('\n',1)[0])
 shutil.disk_usage=lambda p:SimpleNamespace(free=21*G)
 exec('def attach'+src.split('def attach')[1].split('import copy')[0])
 import copy
 engine=Path('../omni_pilot30/engine.py').read_text()
 exec(src[src.index("needle="):src.index("tok=p.AutoTokenizer")])
 compile(engine,'engine','exec')
 model=SimpleNamespace(model=SimpleNamespace(layers=[torch.nn.Identity() for _ in range(4)]))
 state={'active':False};layers=list(range(4));width=8;handles=attach(model,layers)
 p=SimpleNamespace(ids_where=lambda a:torch.where(a[0])[0].tolist())
 key='model';sig='test';j={'key':key}
 d=O/key;d.mkdir()
 def native(block,**kw):
  for l in model.model.layers:l(block)
  return SimpleNamespace(logits=block)
 v=torch.arange(256,dtype=torch.bfloat16).reshape(1,32,8)
 h=torch.zeros(1,32,dtype=torch.bool);h[0,:2]=True
 ids=torch.arange(32)[None,:];pr=ids.float()*0.01
 q=h.clone();q[0,1]=False
 r=dict(passes=0,checks=0,tokens_by_pos={})
 with (d/'hidden.bf16').open('wb') as f,gzip.open(d/'trace.jsonl.gz','wb') as g:
  state.update(bin=f,trace=g)
  collect(native,v,{})
  assert capture(q,[None,h,ids,pr],lambda:(ids,pr,h),32,0,0,r) is q
 put(d/'result.json',enc(r))
 put(d/'meta.json',enc(dict(protocol=sig,job=j,shape=[1,4,32,width],checks=1,width=width,sha={f.name:sha(f) for f in d.iterdir()})))
 assert backup(j)['checks']==1
 [(x,t)]=list(load(d))
 assert x['bf_rank']==[1] and torch.equal(t,v.expand(4,32,8))
 del t
 shutil.disk_usage=lambda p:SimpleNamespace(free=19*G)
 try:guard()
 except SystemExit as e:assert e.code==75
 else:raise AssertionError
print('PASS disk monitor, hooks, labels, resume, BF16')

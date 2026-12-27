import os,sys,hashlib,shutil,gzip,json,zipfile,io,time,importlib,math,tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
O,A,R=map(Path,sys.argv[1:4])
T=O
G=2**30
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
def put(f,b):
 with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as t:
  t.write(b);t.flush();os.fsync(t.fileno())
 os.replace(t.name,f)
def freeze(f,b):
 if f.exists():assert f.read_bytes()==b,('conflict',f)
 else:put(f,b)
def space(root,size=0):
 limit=20*G
 if shutil.disk_usage(root).free<limit+size:
  print('STOP disk reserve',root,limit/G,'GiB',flush=True)
  raise SystemExit(75)
def guard():
 space(O,2**20)
guard()
def attach(model,layers):
 handles=[]
 for i in layers:
  def save(module,args,out,i=i):
   if state['active']:
    v=out if torch.is_tensor(out) else out[0]
    assert v.shape==(1,32,width) and v.dtype==torch.bfloat16 and i not in state['saved'],(i,v.shape,v.dtype)
    state['saved'][i]=v[0].detach().clone()
  handles.append(model.model.layers[i].register_forward_hook(save))
 return handles
def collect(native,block,kw):
 guard()
 state['saved']={};state['active']=True
 try:
  result=native(block,**kw)
  state['logits']=result.logits
  return result
 finally:state['active']=False
def capture(take,args,check,start,step,n,run):
 run['passes']+=1
 h=p.ids_where(args[1]);q=p.ids_where(take)
 ids=args[2][0,h].tolist();pr=args[3][0,h].tolist()
 assert h and q and set(q)<=set(h) and len(h)==len(pr)
 b=start-n
 for i in q:run['tokens_by_pos'][b+i]=ids[h.index(i)]
 gap=max(pr)-sorted(pr)[-2] if len(h)>1 else None
 gate=b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and gap<=.02
 extra=len(h)>len(q) and int(digest(f"{key}/{b}/{step}".encode())[:8],16)%50==0
 x=dict(n=run['passes'],block=b,step=step+1,hidden=h,q=q,chosen=q,tokens=ids,probs=pr,gate=gate,extra=extra,h64_index=None)
 logits=state.pop('logits')
 if gate or extra:
  guard()
  assert logits.shape[:2]==(1,32),logits.shape
  scores=logits[0,h].float().softmax(-1)
  top=scores.topk(2,-1)
  x.update(top2_ids=top.indices.tolist(),top2_probs=top.values.tolist(),entropy=(-(scores*scores.clamp_min(1e-35).log()).sum(-1)).tolist())
  buf=torch.stack([state['saved'][i] for i in layers]).cpu()
  assert torch.isfinite(buf).all().item()
  bt,bp,bs=check()
  conf=bp[0,h].tolist()
  order=sorted(h,key=lambda i:(-conf[h.index(i)],i not in q,i))
  rank=sorted(order[:len(q)])
  x.update(bf_probs=conf,bf_tokens=bt[0,h].tolist(),bf_native=p.ids_where(bs),bf_rank=rank,bf_order=order,h64_index=run['checks'])
  assert x['bf_native'] and set(x['bf_native'])<=set(h)
  space(O,buf.numel()*2+65536)
  state['bin'].write(buf.view(torch.int16).numpy().tobytes())
  run['checks']+=1
 state['saved'].clear()
 state['trace'].write(enc(x)+b'\n')
 if run['passes']%500==0:print(key,'pass',run['passes'],'states',run['checks'],flush=True)
 return take
def verify(d,j):
 m=json.loads((d/'meta.json').read_bytes())
 assert m['job']==j and m['protocol']==sig and m['shape']==[m['checks'],4,32,m['width']]
 assert (d/'hidden.bf16').stat().st_size==math.prod(m['shape'])*2
 for name in ['hidden.bf16','trace.jsonl.gz','result.json']:
  assert sha(d/name)==m['sha'][name],(d,name)
 return m
def backup(j):
 d=O/j['key']
 return verify(d,j) if d.exists() else None
def report():
 n=sum(m['checks'] for m in done)
 msg=f"Verified on /data {len(done)}/200 | states {n} | remaining {200-len(done)}\n"
 for mode in modes:
  v=[m for m in done if m['job']['mode']==mode]
  msg+=f"{mode} {len(v)}/100 states {sum(m['checks'] for m in v)} passes {sum(m['passes'] for m in v)}\n"
 put(O/'index.json',enc(done));put(O/'summary.txt',msg.encode());print(msg,flush=True)
import copy
plan=json.loads((O/'plan.json').read_bytes())
pilot=[x for x in plan if x['pilot']]
assert len(plan)==1000 and len(pilot)==100 and sum(x['split']=='val' for x in pilot)==10
modes=['qumix_k4v4','dllm_kvq_k4v4']
jobs=[dict(key=x['uid']+'_'+m,mode=m,uid=x['uid'],ds=x['ds'],split=x['split']) for x in pilot for m in modes]
archive=R/'h35.zip'
finger=sha(archive)
assert finger=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253',finger
z=zipfile.ZipFile(archive)
sums=json.loads(z.read('manifest.json'))
def get(name):
 b=z.read(name);assert digest(b)==sums[name],name
 return b
assert (A/'probe.py').read_bytes()==get('source/probe.py')
sys.path.insert(0,str(A))
import probe as p
import torch
cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
old=json.loads(get('protocol.json'))
assert old['cap']==24576 and old['model']==str(p.MODEL) and old['revision']==str(p.REV)
policy=p.read(p.KV/'policy.json')
assert policy['v_bits']==4
cal=sha(p.QM/'calibration_k4v4.pt')
assert cal==p.read(O.parent/'dream_omni30_k4v4_h17_h21_24576_v1'/'protocol.json')['cal']
engine=get('source/engine.py').decode()
needle='result=native(block,**qkw)'
assert engine.count(needle)==1 and 'max_new_tokens=24576' in engine
for before,after in [(needle,'result=collect(native,block,qkw)'),('mirror=False','mirror=copy.deepcopy(cache)'),('if kw["store_kv"]:','if kw["store_kv"]:\n            native(block,**dict(kw,past_key_values=mirror))'),('bf=probe32(native,block,qkw,branch["recent"])','bf=native(block,**dict(kw,past_key_values=mirror)).logits')]:
 assert engine.count(before)==1,before
 engine=engine.replace(before,after)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
prompts={}
for x in pilot:
 suffix='\nSolve this task in Python 3 using standard input and standard output. Put the complete runnable program in a single final '+chr(96)*3+'python code block. Do not include tests.' if x['ds']=='code' else '\nPlease put your final answer in \\boxed{}.'
 prompt=tok.apply_chat_template([dict(role='user',content=x['problem']+suffix)],tokenize=False,add_generation_prompt=True,enable_thinking=True)
 assert x['problem'].strip() in prompt
 prompts[x['uid']]=prompt
scope=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace,collect=collect,copy=copy)
exec(compile(engine,'engine64.py','exec'),scope)
scope['record']=capture
protocol=dict(plan=sha(O/'plan.json'),h35=finger,script=sha(Path(__file__)),engine=digest(engine.encode()),model=old['model'],revision=old['revision'],torch=str(torch.__version__),cap=24576,cal=cal,policy=sha(p.KV/'policy.json'),kv=sha(Path(p.kv.__file__)),qm=sha(p.QM/'quant_runner_k4v4.py'),layout='little endian BF16 [sample,layer,position,hidden]; decoder outputs before final norm; zero-based layer IDs; native K4V4; BF16 same-state ranking at H17 gate or 2% sampled choices')
assert sys.byteorder=='little'
sig=digest(enc(protocol))
for root in (O,):
 for name,b in [('protocol.json',enc(protocol)),('plan.json',(O/'plan.json').read_bytes()),('prompts.json',enc(prompts)),('engine64.py',engine.encode()),('collector.py',Path(__file__).read_bytes())]:freeze(root/name,b)
done=[];pending=[]
for j in jobs:
 m=backup(j)
 if m:done.append(m)
 else:pending.append(j)
report()
if pending and sys.argv[4]=='check':
 print('CPU OK',sig,'sample count','unknown')
 sys.exit(0)
if pending:
 assert sys.argv[4]=='run' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-') and torch.cuda.device_count()==1
 tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
 model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
 gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
 assert Path(gen.__file__).read_bytes()==get('source/generation_utils.py')
 qm,params,ck=p.load_qumix()
 assert ck==cal and not getattr(model.config,'use_sliding_window',False)
 depth=len(model.model.layers);width=int(model.config.hidden_size)
 layers=[depth*i//4-1 for i in range(1,5)]
 assert min(layers)>=0 and len(set(layers))==4
 state={'active':False}
 handles=attach(model,layers)
 print('GPU',os.environ['CUDA_VISIBLE_DEVICES'],'layers',layers,'width',width,'GiB/state',4*32*width*2/G)
 for j in pending:
  key=j['key'];print('Starting',key)
  guard()
  d=Path(tempfile.mkdtemp(prefix='.partial_'+key+'_',dir=T))
  start=time.monotonic()

  run=dict(name='control',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={})
  with (d/'hidden.bf16').open('xb') as f,gzip.open(d/'trace.jsonl.gz','wb',compresslevel=2) as g:
   state.update(bin=f,trace=g)
   res=scope['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,prompts[j['uid']],branch=run)
   assert len(res['token_ids'])==res['length']<=24576 and run['passes']>0
   assert state['bin'].tell()==run['checks']*4*32*width*2
   f.flush();os.fsync(f.fileno())
  count=ix=0
  with gzip.open(d/'trace.jsonl.gz','rt') as s:
   for count,line in enumerate(s,1):
    x=json.loads(line);assert x['n']==count
    if x['h64_index'] is not None:
     assert x['h64_index']==ix and len(x['bf_probs'])==len(x['hidden']) and x['bf_rank']
     ix+=1
  assert (count,ix)==(run['passes'],run['checks'])
  put(d/'result.json',enc(res))
  put(d/'meta.json',enc(dict(protocol=sig,passes=count,checks=ix,job=j,layers=layers,width=width,shape=[ix,4,32,width],seconds=time.monotonic()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],sha={f.name:sha(f) for f in d.iterdir()})))
  m=verify(d,j);d.rename(O/key)
  done.append(m);report()
assert len(done)==200
put(O/'FINISHED',enc(dict(protocol=sig,index=sha(O/'index.json'),states=sum(m['checks'] for m in done),passes=sum(m['passes'] for m in done))))
print('COMPLETE',O)

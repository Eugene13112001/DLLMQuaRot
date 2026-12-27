(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo "Need evgeniystep@ext1"; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
o="$b/dream_h64_h35_hidden4x32_24576_v1"
a="$b/dream_attention_commit_0db22f27bf38"
r="$b/dream_h35_bf_audit_24576_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
locks="$HOME/.cache/dream_aime/gpu_locks"
test -x "$py"
for f in "$r/FINISHED" "$r/h35.zip" "$a/probe.py"; do test -s "$f" || { echo "Missing $f"; exit 1; }; done
tmp="/tmp/evgeniystep-dream-$(id -u)-v1"
mkdir -p -m 700 "$tmp"
[[ -O "$tmp" && ! -L "$tmp" && $(stat -c %a "$tmp") == 700 ]] || exit 1
export H64_TMP="$tmp/${o##*/}"
mkdir -p "$o" "$locks" "$H64_TMP"
exec 9>>"$o/queue.lock"
flock -n 9 || { echo "H64 already active"; exit 0; }
unset PYTHONHOME PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
df -hP "$o" "$H64_TMP"
put64(){
 local t
 t=$(mktemp "$o/stage_XXXXXX")
 cat > "$t"
 if [[ -e "$o/$1" ]]; then cmp "$t" "$o/$1" || { echo "Version conflict: $1"; exit 1; }; rm -- "$t"; else mv -n "$t" "$o/$1"; fi
}
put64 h64.py <<'PY64'
import os,sys,hashlib,shutil,gzip,json,zipfile,io,time,importlib,math,tempfile
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
O,A,R=map(Path,sys.argv[1:4])
T=Path(os.environ['H64_TMP'])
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
def space(root,size):
 if shutil.disk_usage(root).free<size+6*G:raise RuntimeError('disk low '+str(root))
def traces(b):
 with gzip.open(io.BytesIO(b),'rt') as s:
  for line in s:yield json.loads(line)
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
 x=next(state['it'])
 state['x']=x
 state['saved']={}
 state['active']=x['gate']
 try:return native(block,**kw)
 finally:state['active']=False
def capture(take,args,check,start,step,n,run):
 x=state.pop('x');h=p.ids_where(args[1]);q=p.ids_where(take)
 ids=args[2][0,h].tolist();pr=args[3][0,h].tolist()
 run['passes']+=1
 for name,v in [('n',run['passes']),('block',start-n),('step',step+1),('hidden',h),('tokens',ids),('probs',pr),('q',q)]:
  assert x[name]==v,('replay drift',key,run['passes'],name,x[name],v)
 assert x['gate']==('local' in x)
 if x['gate']:
  buf=torch.stack([state['saved'][i] for i in layers]).cpu()
  assert torch.isfinite(buf).all().item()
  raw=buf.view(torch.uint16).numpy().tobytes()
  x['h64_index']=run['checks']
  state['bin'].write(raw);run['checks']+=1
  state['saved'].clear()
 else:x['h64_index']=None
 state['trace'].write(enc(x)+b'\n')
 ch=x['chosen']
 run['changed']+=int(ch!=q)
 for k in ch:
  pos=start-n+k
  assert pos>=0 and pos not in run['tokens_by_pos']
  run['tokens_by_pos'][pos]=ids[h.index(k)]
 forced=torch.zeros_like(take);forced[0,ch]=True
 return forced
def verify(d,j):
 m=json.loads((d/'meta.json').read_bytes())
 assert m['job']==j and m['protocol']==sig and m['shape']==[j['checks'],4,32,m['width']]
 assert (d/'hidden.bf16').stat().st_size==math.prod(m['shape'])*2
 for name in ['hidden.bf16','trace.jsonl.gz','result.json']:
  assert sha(d/name)==m['sha'][name],(d,name)
 return m
def backup(j):
 k=j['key'];src=T/k;dst=O/k
 if dst.exists():
  m=verify(dst,j)
  if src.exists():assert (src/'meta.json').read_bytes()==(dst/'meta.json').read_bytes()
  return m
 if not src.exists():return None
 verify(src,j)
 space(O,sum(f.stat().st_size for f in src.iterdir()))
 staging=Path(tempfile.mkdtemp(prefix='.backup_'+k+'_',dir=O))
 for f in src.iterdir():
  with f.open('rb') as a,(staging/f.name).open('xb') as b:
   shutil.copyfileobj(a,b,4*1024**2);b.flush();os.fsync(b.fileno())
 m=verify(staging,j);staging.rename(dst)
 return m
def report():
 n=sum(m['job']['checks'] for m in done)
 text=f'Verified on /data {len(done)}/226 | states {n}/31138 | remaining {226-len(done)}\n'
 for mode in modes:
  v=[m['job'] for m in done if m['job']['mode']==mode]
  text+=f"{mode} {len(v)}/113 states {sum(j['checks'] for j in v)} passes {sum(j['passes'] for j in v)}\n"
 put(O/'summary.txt',text.encode());put(O/'index.json',enc(done));print(text,flush=True)
archive=R/'h35.zip'
finger=sha(archive)
assert finger=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253',finger
z=zipfile.ZipFile(archive)
sums=json.loads(z.read('manifest.json'))
def get(name):
 b=z.read(name);assert digest(b)==sums[name],name
 return b
jobs=json.loads(get('plan.json'));prompts=json.loads(get('source/prompts.json'))
modes=['qumix_k4v4','dllm_kvq_k4v4']
assert len(jobs)==len(set(j['key'] for j in jobs))==226
assert sum(j['passes'] for j in jobs)==756531
assert [sum(j['checks'] for j in jobs if j['mode']==m) for m in modes]==[15417,15721]
assert Counter((j['ds'],j['mode']) for j in jobs)=={(d,m):n for d,n in [('omni',30),('aime',83)] for m in modes}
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
engine=engine.replace(needle,'result=collect(native,block,qkw)')
scope=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace,collect=collect)
exec(compile(engine,'engine64.py','exec'),scope)
scope['record']=capture
protocol=dict(h35=finger,script=sha(Path(__file__)),engine=digest(engine.encode()),model=old['model'],revision=old['revision'],torch=str(torch.__version__),cap=24576,cal=cal,policy=sha(p.KV/'policy.json'),kv=sha(Path(p.kv.__file__)),qm=sha(p.QM/'quant_runner_k4v4.py'),layout='little endian BF16 [gate,layer,position,hidden]; decoder outputs before final norm; zero-based layer IDs; H17 forced positions; H35 labels')
assert sys.byteorder=='little'
sig=digest(enc(protocol))
for root in (O,T):
 for name,b in [('protocol.json',enc(protocol)),('plan.json',get('plan.json')),('prompts.json',get('source/prompts.json')),('engine64.py',engine.encode()),('collector.py',Path(__file__).read_bytes())]:freeze(root/name,b)
done=[];pending=[]
for j in jobs:
 k=j['key'];assert k==f"{j['ds']}_{int(j['id'])}_{j['mode']}" and j['length']<=24576 and digest(prompts[k].encode())==j['prompt_sha']
 assert json.loads(get(k+'.json'))['trace_sha']==sums[k+'.jsonl.gz']
 m=backup(j)
 if m:done.append(m)
 else:pending.append(j)
report()
if pending and sys.argv[4]=='check':
 print('CPU OK',sig,'remaining states',sum(j['checks'] for j in pending))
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
 print('GPU',os.environ['CUDA_VISIBLE_DEVICES'],'layers',layers,'width',width,'GiB',31138*4*32*width*2/G)
 for j in pending:
  key=j['key'];print('Starting',key,j['checks'])
  size=j['checks']*4*32*width*2+128*2**20
  for root in (O,T):space(root,size)
  d=Path(tempfile.mkdtemp(prefix='.partial_'+key+'_',dir=T))
  start=time.monotonic()
  ref=json.loads(get('source/'+key+'.json'))
  run=dict(name='control',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={})
  with (d/'hidden.bf16').open('xb') as f,gzip.open(d/'trace.jsonl.gz','wb',compresslevel=2) as g:
   state.update(it=traces(get(key+'.jsonl.gz')),bin=f,trace=g)
   res=scope['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,prompts[key],branch=run)
   assert next(state['it'],None) is None and 'x' not in state
   assert res['token_ids']==ref['token_ids'] and res['length']==j['length']<=24576
   assert (run['passes'],run['checks'],run['changed'])==(j['passes'],j['checks'],j['swaps'])
   f.flush();os.fsync(f.fileno())
  count=ix=0
  with gzip.open(d/'trace.jsonl.gz','rt') as s:
   for count,line in enumerate(s,1):
    x=json.loads(line);assert x['n']==count
    if x['gate']:
     assert x['h64_index']==ix and len(x['bf_probs'])==len(x['hidden']) and x['bf_rank']
     ix+=1
  assert (count,ix)==(j['passes'],j['checks'])
  put(d/'result.json',enc(res))
  put(d/'meta.json',enc(dict(protocol=sig,job=j,layers=layers,width=width,shape=[ix,4,32,width],seconds=time.monotonic()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],sha={f.name:sha(f) for f in d.iterdir()})))
  verify(d,j);d.rename(T/key)
  done.append(backup(j));report()
assert len(done)==226 and sum(m['job']['checks'] for m in done)==31138
put(O/'FINISHED',enc(dict(protocol=sig,index=sha(O/'index.json'),states=31138,passes=756531)))
print('COMPLETE',O)
PY64
put64 queue64.sh <<'SH64'
set -euo pipefail
py=$1; o=$2; a=$3; r=$4; locks=$5
while (( $(df -Pk "$o" | awk 'NR==2 {print $4}') < 5242880 )); do echo "Waiting for 5 GiB disk"; sleep 120; done
echo "$(date -Is) H64 CPU validation" 
"$py" -P -u "$o/h64.py" "$o" "$a" "$r" check
[[ ! -f "$o/FINISHED" ]] || exit 0
declare -A until_time=()
while [[ ! -f "$o/FINISHED" ]]; do
  for root in "$H64_TMP" "$o"; do
    while (( $(df -Pk "$root" | awk 'NR==2 {print $4}') < 8388608 )); do echo "$(date -Is) waiting disk $root"; sleep 120; done
  done
  if (( $(df -Pk "$o" | awk 'NR==2 {print $4}') < 5242880 )); then
    echo "$(date -Is) waiting for 5 GiB disk"
    sleep 120; continue
  fi
  while read -r i uuid free mode; do
    [[ "$i" =~ ^[0-6]$ && "$uuid" == GPU-* && "$free" =~ ^[0-9]+$ && "$mode" == Default ]] || continue
    (( free >= 57344 && $(date +%s) >= ${until_time[$i]:-0} )) || continue
    exec 8>>"$locks/$uuid.lock"
    if ! flock -n 8; then exec 8>&-; continue; fi
    sleep 3
    read -r idx mem kind < <(timeout 30s nvidia-smi -i "$uuid" --query-gpu=index,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',') || { exec 8>&-; continue; }
    if [[ "$idx" != "$i" || "$kind" != Default || ! "$mem" =~ ^[0-9]+$ ]] || (( mem<57344 )); then
      exec 8>&-; continue
    fi
    attempt=$(mktemp "$o/attempt_XXXXXX.log")
    echo "$(date -Is) GPU=$idx UUID=$uuid free=$mem log=$attempt"
    rc=0
    CUDA_VISIBLE_DEVICES="$uuid" "$py" -P -u "$o/h64.py" "$o" "$a" "$r" run </dev/null >"$attempt" 2>&1 || rc=$?
    exec 8>&-
    tail -n 10 "$attempt"
    if [[ -f "$o/FINISHED" ]]; then echo "COMPLETE $o/index.json"; exit 0; fi
    if grep -Eqi 'CUDA out of memory|OutOfMemoryError|disk low|No space left on device|devices are busy' "$attempt"; then
      until_time[$i]=$(( $(date +%s)+900 ))
      echo "$(date -Is) resource error, retrying after cooldown"
      break
    fi
    echo "Worker exit=$rc, inspect $attempt"; exit 1
  done < <(timeout 30s nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
  echo "$(date -Is) Waiting for Default GPU 0-6 with 56 GiB"
  sleep 60
done
SH64
put64 read64.py <<'LOAD64'
from pathlib import Path
import json,gzip,torch
def load(folder):
    d=Path(folder)
    m=json.loads((d/'meta.json').read_bytes())
    shape=m['shape']
    states=torch.from_file(str(d/'hidden.bf16'),shared=False,size=shape[0]*4*32*shape[-1],dtype=torch.bfloat16).reshape(shape) if shape[0] else torch.empty(shape,dtype=torch.bfloat16)
    with gzip.open(d/'trace.jsonl.gz','rt') as s:
        for line in s:
            x=json.loads(line)
            if x['h64_index'] is not None:
                yield x,states[x['h64_index']]
LOAD64
bash -n "$o/queue64.sh"
"$py" -I -m py_compile "$o/h64.py" "$o/read64.py"
if [[ -f "$o/FINISHED" ]]; then cat "$o/summary.txt"; exit 0; fi
log=$(mktemp "$o/queue_XXXXXX.log")
nohup bash "$o/queue64.sh" "$py" "$o" "$a" "$r" "$locks" 9>&9 </dev/null >"$log" 2>&1 &
pid=$!
echo "H64 PID=$pid | GPU 0-6 Default only | cap=24576"
echo "Log=$log | status=$o/summary.txt | index=$o/index.json"
echo "Working=$H64_TMP | backup=$o"
sleep 4
tail -n 10 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
)

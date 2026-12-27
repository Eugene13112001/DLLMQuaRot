(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'РќСѓР¶РµРЅ evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
out="$base/dream_aime89_kv_dynamics_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "РћС‡РµСЂРµРґСЊ СѓР¶Рµ Р°РєС‚РёРІРЅР°: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { echo "$out/digits.zip"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
rank="$base/dream_aime90_bf_rank_k4v4_v1"
test -s "$att/probe.py"
test -s "$rank/replay90.py"
test -x "$py"
df -hP "$out"
cat >"$out/worker.py" <<'PY'
import sys,json,gzip,zipfile,importlib,hashlib,shutil
from pathlib import Path
from types import SimpleNamespace
out,att,rank=map(Path,sys.argv[1:4])
sys.path.insert(0,str(att))
import probe as p, torch
src=(rank/'replay90.py').read_text()
key='return decision(diagnostic,bf,block,mask,step)'
assert src.count(key)==1
src=src.replace(key,key+',result.logits,bf')
cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
assert tok.encode('0123456789',add_special_tokens=False)==list(range(15,25))
policy=p.read(p.KV/'policy.json')
cal=p.digest((p.QM/'calibration_k4v4.pt').read_bytes())
ph=p.digest((p.KV/'policy.json').read_bytes())
sig=p.digest(Path(__file__).read_bytes()+src.encode()+Path(p.__file__).read_bytes()+cal.encode()+ph.encode())
jobs=[]
for i in [*range(60,90),*range(2005,2065)]:
 if i==62:continue
 for m in ['qumix','dllm_kvq']:
  mode=m+'_k4v4'
  stem=f'{i}_{mode}'
  ref=rank/(stem+'_control.json')
  tr=ref.with_suffix('.jsonl.gz')
  item=p.QM/f'qumix_{i}.json' if m=='qumix' else p.KV/f'kvq_{i}.json'
  prompt=p.read(p.KV/f'kvq_{i}.json')['meta']['prompt']
  a=p.read(item);r=p.read(ref)
  assert a['token_ids']==r['token_ids'] and r['id']==i and r['mode']==mode
  if m=='qumix':
   assert a['calibration_sha256']==cal and a['prompt_sha256']==p.digest(prompt.encode())
   assert a['block']==32 and a['threshold']==.9
  else:assert a['meta']['policy_hash']==ph
  dest=out/(stem+'.json')
  meta=dict(id=i,mode=mode,ref=str(ref),trace=str(tr),source=str(item),sig=sig,
    ref_hash=p.digest(ref.read_bytes()),trace_hash=p.digest(tr.read_bytes()),
    source_hash=p.digest(item.read_bytes()),prompt_hash=p.digest(prompt.encode()))
  files=[out/(stem+s) for s in ('.jsonl.gz','.digits.gz')]
  if dest.exists():
   d=p.read(dest)
   assert d['meta']==meta and d['hashes']==[p.digest(f.read_bytes()) for f in files],stem
  else:jobs.append((meta,dest,files,prompt))
print('Checked',178-len(jobs),'/178 | remaining',len(jobs))
if sys.argv[4]=='check':sys.exit()
def record(take,args,check,start,step,n,run):
 s,t,q,_,ch,h,a,pr,_,_=json.loads(next(trace))
 assert (s,t)==(start-n,step+1) and q==ch==p.ids_where(take)
 assert h==p.ids_where(args[1]) and a==args[2][0,h].tolist()
 assert pr==args[3][0,h].tolist()
 (bt,bp,bs),ql,bl=check()
 b=p.ids_where(bs)
 lp=torch.stack([ql[0],bl[0]]).float().log_softmax(-1)
 top=lp.topk(2,-1).indices
 first=torch.stack([args[2][0],bt[0]])
 second=torch.where(top[:,:,0]==first,top[:,:,1],top[:,:,0])
 top=torch.stack([first,second],-1)
 cand=top.permute(1,0,2).reshape(len(ql[0]),4)
 prev=run.get('prev') if step else None
 cols=cand if prev is None else torch.cat([cand,prev[1]],1)
 def readlp(v):
  return v.gather(2,cols[None].expand(2,-1,-1))[:,h].transpose(0,1).tolist()
 cur=readlp(lp)
 old=readlp(prev[0]) if prev is not None else None
 cols=cols[h].tolist()
 run['prev']=(lp,cand)
 for k,j in enumerate(h):
  assert cols[k][0]==a[k] and cols[k][0]!=cols[k][1] and cols[k][2]!=cols[k][3]
  row=[s,t,j,cols[k],cur[k],old[k] if old else None,j in q,j in b]
  line=json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'
  full.write(line)
  if j in q:
   run['tokens_by_pos'][s+j]=a[k]
   if 15<=a[k]<=24:digits.write(line)
 run['passes']+=1
 return take
scope=dict(vars(p),record=record,SimpleNamespace=SimpleNamespace)
exec(compile(src,'replay90.py','exec'),scope)
if jobs:
 model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
 gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
 qm,params,sha=p.load_qumix()
 assert sha==cal
for meta,dest,files,prompt in jobs:
 assert shutil.disk_usage(out).free>5*2**30,'Low disk space'
 print('Starting',dest.stem)
 ref=p.read(Path(meta['ref']))
 c=dict(id=meta['id'],mode=meta['mode'],gold=ref['gold'],query_offsets=[])
 tmp=[Path(str(f)+'.part') for f in files]
 run=dict(name='control',start=-1,step=-1,changed=0,tokens_by_pos={},passes=0)
 with gzip.open(meta['trace'],'rt') as trace,gzip.open(tmp[0],'wt',compresslevel=2) as full,gzip.open(tmp[1],'wt',compresslevel=2) as digits:
  _,_,res=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(p.read(Path(meta['source'])),prompt),branch=run)
  assert next(trace,None) is None and res['nfe']==ref['nfe'] and res['correct']==ref['correct']
 for f,g in zip(tmp,files):f.replace(g)
 d=dict(meta=meta,hashes=[p.digest(f.read_bytes()) for f in files],result=res,passes=run['passes'])
 tmp=dest.with_suffix('.tmp')
 tmp.write_text(json.dumps(d));tmp.replace(dest)
 print('Verified',len(list(out.glob('*_k4v4.json'))),'/178',dest.stem)
with zipfile.ZipFile(out/'digits.part','w') as z:
 for pat in ('*_k4v4.json','*.digits.gz','worker.py'):
  for f in sorted(out.glob(pat)):z.write(f,f.name)
assert len(z.namelist())==357
(out/'digits.part').replace(out/'digits.zip')
(out/'FINISHED').write_text('178/178\n')
print('COMPLETE',out/'digits.zip')
PY
CUDA_VISIBLE_DEVICES="" "$py" -u "$out/worker.py" "$out" "$att" "$rank" check
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" "$rank" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
while :; do
  while IFS=, read -r idx uuid free mode; do
    idx=${idx//[[:space:]]/}
    [[ $idx =~ ^[0-9]+$ ]] || continue
    uuid=${uuid//[[:space:]]/}
    free=${free//[[:space:]]/}
    mode=${mode//[[:space:]]/}
    [[ ( "$mode" == Default || "$mode" == Exclusive_Process ) && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    if [[ "$mode" == Exclusive_Process ]]; then
      apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || continue
      [[ -z "$apps" ]] || continue
    fi
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=64*2**30'; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "$(date -Is) GPU=$idx UUID=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/worker.py" "$out" "$att" "$4" run </dev/null >"$attempt" 2>&1; then
        echo "$out/digits.zip"
        exit 0
      else
        rc=$?
        tail -n 15 "$attempt"
        grep -Eiq 'CUDA out of memory|CUDA-capable device.*busy' "$attempt" || exit "$rc"
      fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k3,3nr)
  echo "$(date -Is) Waiting for any available GPU with 64 GiB"
  sleep 60
done
QUEUE
echo "Dynamics PID=$! | log=$log | results=$out"
)

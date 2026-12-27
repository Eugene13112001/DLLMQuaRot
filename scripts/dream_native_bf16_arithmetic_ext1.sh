(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'РќСѓР¶РµРЅ evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
out="$base/dream_aime89_native_bf16_arithmetic_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "РћС‡РµСЂРµРґСЊ СѓР¶Рµ Р°РєС‚РёРІРЅР°: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { echo "$out/bf16_traces.zip"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
test -s "$att/probe.py"
cat >"$out/worker.py" <<'PY'
import sys,json,hashlib,gzip,importlib,os,zipfile
from pathlib import Path
out,att=map(Path,sys.argv[1:3])
sys.path.insert(0,str(att))
import probe as p
import torch
ids=[i for i in [*range(60,90),*range(2005,2065)] if i!=62]
cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
assert tok.encode('0123456789',add_special_tokens=False)==list(range(15,25))
def inputs(i):
    path=p.KV/f'bf16_{i}.json'
    ref=p.read(path)
    prompt=p.read(p.KV/f'kvq_{i}.json')['meta']['prompt']
    q=p.read(p.QM/f'qumix_{i}.json')
    assert q['block']==32 and q['threshold']==.9 and q['prompt_sha256']==p.digest(prompt.encode())
    assert ref['nfe']==q['bf16_nfe'] and len(ref['token_ids'])==q['bf16_tokens']
    return path,ref,prompt,q
def verify(dest,ref):
    obj=p.read(dest)
    assert obj['token_ids']==ref['token_ids'] and obj['nfe']==ref['nfe']
    g=dest.with_suffix('.jsonl.gz')
    assert obj['trace_sha256']==p.digest(g.read_bytes())
    with gzip.open(g,'rt') as f:
        assert sum(1 for _ in f)>0
for i in ids:
    path,ref,_,_=inputs(i)
    dest=out/f'{i}_bf16_control.json'
    if dest.exists():verify(dest,ref)
print('CPU OK | 89 BF16 references | native B32 .9 greedy 16384')
if sys.argv[3]=='check':sys.exit(0)
model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
assert not getattr(model.config,'use_sliding_window',False)
@torch.inference_mode()
def run(prompt,ref,f):
    prompt_ids=tok(prompt,add_special_tokens=False,return_tensors='pt').input_ids.cuda()
    n=prompt_ids.shape[1]; start=None;step=0;commits={}
    native=model.forward;select=gen._select_transfer_index
    def observe(block,**kw):
        nonlocal start,step
        if not kw['store_kv']:
            s=int(kw['position_ids'][0,0])
            if s!=start:start,step=s,0
            step+=1
        return native(block,**kw)
    def capture(*args,**kw):
        take=select(*args,**kw)
        masked,t,pr=args[1:4]; q=p.ids_where(take);h=p.ids_where(masked)
        assert start is not None and q and set(q)<=set(h)
        ts=t[0,h].tolist()
        for j in q:
            pos=start-n+j
            assert pos>=0 and pos not in commits
            commits[pos]=ts[h.index(j)]
        f.write(json.dumps([start-n,step,q,None,q,h,ts,pr[0,h].tolist(),None,None],separators=(',',':'))+'\n')
        return take
    model.forward=observe;gen._select_transfer_index=capture
    try:
        res=model.block_diffusion_generate(input_ids=prompt_ids,max_new_tokens=16384,block_length=32,
             temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        model.forward=native;gen._select_transfer_index=select
    ts=res.sequences[0,n:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    ts=ts[:next((j for j,t in enumerate(ts) if t in stops),len(ts))]
    assert all(commits.get(j)==t for j,t in enumerate(ts))
    assert ts==ref['token_ids'],('BF16 mismatch',next((j for j,(a,b) in enumerate(zip(ts,ref['token_ids'])) if a!=b),min(len(ts),len(ref['token_ids']))))
    assert int(res.nfe)==ref['nfe']
    return ts
for k,i in enumerate(ids,1):
    path,ref,prompt,q=inputs(i)
    dest=out/f'{i}_bf16_control.json'
    if dest.exists():continue
    print('Starting',i)
    trace=dest.with_suffix('.jsonl.gz');tmp=trace.with_suffix('.part')
    with gzip.open(tmp,'wt',compresslevel=3) as f:ts=run(prompt,ref,f)
    tmp.replace(trace)
    obj=dict(id=i,mode='bf16',token_ids=ts,text=tok.decode(ts,skip_special_tokens=True),nfe=ref['nfe'],
        source=str(path),source_sha256=p.digest(path.read_bytes()),trace_file=str(trace),trace_sha256=p.digest(trace.read_bytes()),
        correct=int(q['bf16_correct']),revision=p.REV,prompt_sha256=q['prompt_sha256'],torch=str(torch.__version__))
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8');tmp.replace(dest)
    verify(dest,ref);print(f'Verified {k}/89 ID={i} NFE={ref["nfe"]}')
archive=out/'bf16_traces.zip'
with zipfile.ZipFile(out/'archive.part','w',zipfile.ZIP_DEFLATED) as z:
    for i in ids:
        for suff in ['json','jsonl.gz']:
            f=out/f'{i}_bf16_control.{suff}';z.write(f,f.name)
    z.write(Path(__file__),'worker.py')
with zipfile.ZipFile(out/'archive.part') as z:assert z.testzip() is None
(out/'archive.part').replace(archive)
(out/'FINISHED').write_text('89/89\n')
print('COMPLETE',archive)
PY
CUDA_VISIBLE_DEVICES="" "$py" "$out/worker.py" "$out" "$att" check
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" >"$log" 2>&1 <<'QUEUE' &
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
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/worker.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
        echo "$out/bf16_traces.zip"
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
echo "BF16 PID=$! | log=$log | results=$out"
)

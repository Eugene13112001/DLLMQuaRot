(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || exit 1
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
att="$b/dream_attention_commit_0db22f27bf38"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
test -s "$att/probe.py"
test -s "$b/dream_aime90_bf_rank_k4v4_v1/rank.py"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
mkdir -p "$HOME/.cache/dream_aime/gpu_locks"
out=$(mktemp -d "$b/dream_five_switches_XXXXXX")
cat >"$out/check.py" <<'PY'
import sys,json,gzip
from pathlib import Path
root=Path(sys.argv[1]).parent
rank=root/'dream_aime90_bf_rank_k4v4_v1'
src=(rank/'rank.py').read_text()
head,sep,_=src.partition('if sys.argv[3]=="check":')
assert sep
exec(compile(head,str(rank/'rank.py'),'exec'))
cases=[(2028,1,1617,3,2),(2038,0,2898,5,6),(2041,0,931,1,3),
       (2045,1,2250,6,7),(2061,0,11939,0,2)]
class Done(Exception): pass
def watch(take,args,check,start,step,n,run):
    s,t,q,_,ch,h,a,pr,_,_=json.loads(next(trace))
    assert (start-n,step+1)==(s,t) and p.ids_where(take)==q==ch
    assert p.ids_where(args[1])==h and args[2][0,h].tolist()==a
    j=pos-s
    if j in h:
        bt,bp,bs=check()
        k=h.index(j)
        def dec(x): return tok.decode([int(x)])
        rows.append(dict(block=s,step=t,Q=dec(a[k]),Qprob=pr[k],
          BF=dec(bt[0,j]),BFprob=float(bp[0,j]),BFtake=j in p.ids_where(bs),
          BFpositions=[s+u for u in p.ids_where(bs)],
          opened=[[s+u,dec(a[h.index(u)])] for u in ch]))
        if j in ch: raise Done
    return take
scope['record']=watch
model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
qm,params,sha=p.load_qumix()
assert sha==cal
summary=[]
for i,m,pos,right,wrong in cases:
    mode=modes[m]
    c,item,prompt,path=inputs(i,mode)
    f=rank/f'{i}_{mode}_control.jsonl.gz'
    rows=[]
    print('Starting',i,mode,pos)
    with gzip.open(f,'rt') as trace:
        try:
            scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),
                            branch=dict(start=-1,step=-1,changed=0,name='control'))
        except Done: pass
        else: raise RuntimeError('Target missing')
    x,y=rows[-2:]
    assert x['block']==y['block'] and x['step']+1==y['step']
    assert (x['Q'],y['Q'])==(str(right),str(wrong))
    same=x['BF']==str(right) and y['BF']==str(wrong)
    result=dict(id=i,mode=mode,pos=pos,source=str(f),history=rows,
                same_switch=same,previously_taken=any(r['BFtake'] for r in rows[:-1]))
    save(out/f'{i}.json',result)
    summary.append(result)
    print(i,'Q',right,'->',wrong,'BF',x['BF'],'->',y['BF'],'same',same,
          'BF would take earlier',result['previously_taken'],'BF take now',y['BFtake'])
    print('Opened:',x['opened'])
save(out/'summary.json',summary)
print('COMPLETE',sum(r['same_switch'] for r in summary),'/5 same BF switches')
PY
nohup bash -s -- "$py" "$out" "$att" >"$out/queue.log" 2>&1 <<'QUEUE' &
set -euo pipefail
while :; do
  while read -r idx uuid free mode; do
    [[ $free =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    if [[ $mode == Exclusive_Process ]]; then
      apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || continue
      [[ -z $apps ]] || continue
    else
      [[ $mode == Default ]] || continue
    fi
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    export CUDA_VISIBLE_DEVICES="$uuid"
    if "$1" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=64*2**30' </dev/null; then
      echo "$(date -Is) GPU $idx"
      exec "$1" -u "$2/check.py" "$2" "$3" run </dev/null
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
  echo "$(date -Is) Waiting for GPU"
  sleep 60
done
QUEUE
echo "PID=$! | log=$out/queue.log | results=$out/summary.json"
)

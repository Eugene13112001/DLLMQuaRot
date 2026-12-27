(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
out="$base/dream_aime90_bf_rank_k4v4_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Очередь уже активна: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { cat "$out/summary.txt"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
test -s "$att/probe.py"
cat >"$out/rank.py" <<'PY'
import sys,json,hashlib,inspect,importlib,gzip,csv,math
from pathlib import Path
from types import SimpleNamespace
def rank_positions(q,hidden,conf):
    # BF ties: retain native K4/V4 selections, then prefer lower index.
    assert 0<len(q)<=len(hidden) and all(math.isfinite(conf[j]) for j in hidden)
    order=sorted(hidden,key=lambda j:(-conf[j],j not in q,j))
    k=len(q)
    return sorted(order[:k]), k<len(order) and conf[order[k-1]]==conf[order[k]]
if sys.argv[1]=="demo":
    for q,h,c in [([0,2],[0,1,2],[.95,.93,.88]),([2],[0,1,2],[.89,.8,.2]),
                  ([2],[0,1,2],[.7,.3,.7]),([1,2],[1,2],[1.,.4,.3])]:
        chosen,tie=rank_positions(q,h,c)
        print("Q",q,"BF-rank",chosen,"tie",tie,"Q tokens",["abc"[j] for j in chosen])
    sys.exit()
out, att = map(Path, sys.argv[1:3])
sys.path.insert(0,str(att))
import probe as p
import torch

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)

import csv, math, hashlib
from types import SimpleNamespace



def record(take,args,check,start,step,n,run):
    masked,ids,prob=args[1:4]
    q=p.ids_where(take)
    hidden=p.ids_where(masked)
    assert q and set(q)<=set(hidden)
    if run["name"]=="control":
        chosen=q
        run["trace"].write(json.dumps([start-n,step+1,q,None,q,hidden,ids[0,hidden].tolist(),prob[0,hidden].tolist(),None,None])+"\n")
    else:
        bt,bp,bs=check()
        b=p.ids_where(bs)
        assert b and set(b)<=set(hidden)
        chosen,tie=rank_positions(q,hidden,bp[0].tolist())
        assert len(chosen)==len(q) and set(chosen)<=set(hidden)
        run["boundary_ties"]+=int(tie)
        run["different"]+=int(q!=b)
        run["count_change"]+=int(len(q)!=len(b))  # hypothetical BF-full only
        run["clean"]+=int(chosen!=q and all(int(ids[0,j])==int(bt[0,j]) for j in set(q)^set(chosen)))
        run["changed"]+=int(chosen!=q)
        run["distinct"]+=int(chosen!=b)
        run["bf_calls"]+=1
        run["trace"].write(json.dumps([start-n,step+1,q,b,chosen,hidden,ids[0,hidden].tolist(),
             prob[0,hidden].tolist(),bt[0,hidden].tolist(),bp[0,hidden].tolist()],separators=(",",":"))+"\n")
    for j in chosen:
        pos=start-n+j
        assert pos>=0 and pos not in run["tokens_by_pos"]
        run["tokens_by_pos"][pos]=int(ids[0,j])
    if chosen==q:return take
    outmask=torch.zeros_like(take)
    outmask[0,chosen]=True
    return outmask

source = inspect.getsource(p.replay)
def replace_section(a,b,new):
    global source
    assert source.count(a)==1 and source.count(b)==1, (a,b)
    left = source.index(a)
    right = source.index(b,left)
    source = source[:left]+new+source[right:]

replace_section("        positions=[p for p in range","    select=gen._select_transfer_index",
"""        def check_bf():
            bf=native(block,**dict(kw,past_key_values=mirror)).logits
            return decision(diagnostic,bf,block,mask,step)
        latest=check_bf
        return result

""")
replace_section("        if latest is not None","    model.forward=observe",
"""        take=record(take,args,latest,active_start,step,n,branch)
        intervened=branch["changed"]>0
        return take
    generator=gen
    diagnostic=SimpleNamespace(**vars(gen))
""")
replace_section("    if branch is None:\n        assert int(res.nfe)", "    after=item[",
"""    if branch["name"]=="control":
        assert tokens==expected, "Control differs from archived token sequence"
        assert int(res.nfe)==item["qumix_nfe" if is_qm else "nfe"]
    else:
        if not intervened: assert tokens==expected
    assert all(branch["tokens_by_pos"].get(i)==t for i,t in enumerate(tokens)), "Committed token mismatch"
    branch["tokens"]=tokens
""")
scope=dict(vars(p),record=record,SimpleNamespace=SimpleNamespace)
exec(compile(source,"replay90.py","exec"),scope)
(out/"replay90.py").write_text(source)
modes=["qumix_k4v4","dllm_kvq_k4v4"]
ids=[*range(60,90),*range(2005,2065)]
policy_path=p.KV/"policy.json"
policy=p.read(policy_path)
cal=p.digest((p.QM/"calibration_k4v4.pt").read_bytes())
policy_sha=p.digest(policy_path.read_bytes())
assert policy["v_bits"]==4
def inputs(i,mode):
    qpath=p.QM/f"qumix_{i}.json"
    kpath=p.KV/f"kvq_{i}.json"
    q,k=p.read(qpath),p.read(kpath)
    prompt=k["meta"]["prompt"]
    assert q["id"]==i and q["calibration_sha256"]==cal
    assert q["prompt_sha256"]==p.digest(prompt.encode())
    assert k["meta"]["policy_hash"]==policy_sha
    assert q["block"]==32 and q["threshold"]==.9
    item,path=(q,qpath) if mode==modes[0] else (k,kpath)
    c=dict(id=i,mode=mode,gold=q["accepted_answers"],query_offsets=[],bf_correct=int(q["bf16_correct"]))
    return c,item,prompt,path
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
sig=p.digest(Path(__file__).read_bytes()+Path(p.__file__).read_bytes()+source.encode()+cal.encode()+policy_sha.encode())
def key(path,prompt,c):
    return p.digest(path.read_bytes()+prompt.encode()+json.dumps(c,sort_keys=True).encode()+sig.encode())
arms=("control","bf_rank")
def baseline(item,mode,c):
    text=tok.decode(item["token_ids"],skip_special_tokens=True)
    after=item["after_think"] if mode==modes[0] else item["meta"]["after_think"]
    pred=p.answer(text,after)
    return dict(pred=pred,correct=int(pred in c["gold"]),length=len(item["token_ids"]),nfe=item["qumix_nfe" if mode==modes[0] else "nfe"])
if sys.argv[3]=="check":
    for m in modes:
        good=bf=0
        for i in ids:
            c,item,prompt,path=inputs(i,m)
            good+=baseline(item,m,c)["correct"]
            bf+=c["bf_correct"]
            for name in arms:
                dest=out/f"{i}_{m}_{name}.json"
                if dest.exists():
                    r=p.read(dest)
                    assert r["key"]==key(path,prompt,c) and r["name"]==name
                    assert Path(r["trace_file"]).is_file()
        print(m,"BF16",bf,"K4/V4",good)
        assert (bf,good)==(58,48 if m==modes[0] else 49)
    print("BF-rank CPU OK | 90 x 2 | native b32 t=.9 cap=16384 | unchanged archives")
    sys.exit()
def report(rows):
    tmp=out/"per_id.tmp"
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/"per_id.csv")
    lines=[f"Verified {len(rows)}/180 | pilot 62 excluded below"]
    for mode in modes:
        g=[r for r in rows if r["mode"]==mode and r["id"]!=62]
        if not g:continue
        lines.append(f"{mode} n={len(g)} BF16={sum(r['bf_correct'] for r in g)} original={sum(r['control_correct'] for r in g)}")
        for a,b in (("bf_rank","control"),):
            wins=[r["id"] for r in g if r[a+"_correct"]>r[b+"_correct"]]
            lost=[r["id"] for r in g if r[a+"_correct"]<r[b+"_correct"]]
            m=len(wins)+len(lost)
            pv=min(1.,2*sum(math.comb(m,j) for j in range(min(len(wins),len(lost))+1))/2**m)
            lines.append(f"{a} vs {b}: wins={wins} losses={lost} McNemar p={pv:.5g}")
        losses=[r for r in g if r["bf_correct"] and not r["control_correct"]]
        lines.append("BF-rank changed passes=%d, BF calls=%d, ties=%d" % tuple(sum(r["bf_rank_"+k] for r in g) for k in ("changed","bf_calls","boundary_ties")))
        for a in arms[1:]:
            lines.append(f"{a} correct={sum(r[a+'_correct'] for r in g)} recovered={sum(r[a+'_correct'] for r in losses)}/{len(losses)}")
    tmp=out/"summary.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(out/"summary.txt")
model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit(".",1)[0]+".generation_utils")
qm,params,sha=p.load_qumix()
assert sha==cal and not getattr(model.config,"use_sliding_window",False)
rows=[]
for i in [62]+[u for u in ids if u!=62]:
    for mode in modes:
        c,item,prompt,path=inputs(i,mode)
        signature=key(path,prompt,c)
        row=dict(id=i,mode=mode,bf_correct=c["bf_correct"],pilot=int(i==62),source=str(path))
        for name in arms:
            dest=out/f"{i}_{mode}_{name}.json"
            if not dest.exists():
                print("Starting",i,mode,name,flush=True)
                trace=dest.with_suffix(".jsonl.gz")
                tmp=trace.with_suffix(".part")
                run=dict(name=name,start=-1,step=-1,tokens_by_pos={},boundary_ties=0,different=0,count_change=0,clean=0,changed=0,distinct=0,bf_calls=0)
                with gzip.open(tmp,"wt",compresslevel=2) as f:
                    run["trace"]=f
                    _,_,r=scope["replay"](model,tok,gen,c,policy["policy"],qm,params,(item,prompt),branch=run)
                if name=="control":
                    assert r==baseline(item,mode,c)
                else:
                    assert run["bf_calls"]>0
                tmp.replace(trace)
                r.update(id=i,mode=mode,name=name,key=signature,source=str(path),token_ids=run["tokens"],
                    text=tok.decode(run["tokens"],skip_special_tokens=True),gold=c["gold"],trace_file=str(trace),
                    stats={k:run[k] for k in ("boundary_ties","different","count_change","clean","changed","distinct","bf_calls")})
                save(dest,r)
            r=p.read(dest)
            assert r["key"]==signature and r["name"]==name
            for field in ("correct","pred","length","nfe","trace_file"):
                row[name+"_"+field]=r[field]
            row[name+"_file"]=str(dest)
            row.update({name+"_"+k:v for k,v in r["stats"].items()})
            print("Saved",dest.name,r["pred"],r["stats"],flush=True)
        rows.append(row)
        report(rows)
        print(f"Verified {len(rows)}/180",i,mode,flush=True)
assert len(rows)==180
(out/"FINISHED").write_text("180/180\n")
PY
CUDA_VISIBLE_DEVICES="" "$py" "$out/rank.py" "$out" "$att" check
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
while :; do
  while IFS=, read -r idx uuid free mode; do
    idx=${idx//[[:space:]]/}
    [[ $idx =~ ^[0-3]$ ]] || continue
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
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/rank.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
        cat "$out/summary.txt"
        exit 0
      else
        rc=$?
        tail -n 15 "$attempt"
        grep -Eiq 'CUDA out of memory|CUDA-capable device.*busy' "$attempt" || exit "$rc"
      fi
    fi
    exec 8>&-
  done < <(nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k3,3nr)
  echo "$(date -Is) Waiting for GPU 0/1/2/3 with 64 GiB"
  sleep 60
done
QUEUE
echo "BF-rank PID=$! | log=$log | results=$out"
)

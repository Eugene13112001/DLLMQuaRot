(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
old="$base/dream_aime90_forced_digit_order_v1"
out="$base/dream_aime90_full_order_k4v4_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Очередь уже активна: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { cat "$out/summary.txt"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
test -s "$old/run90.py"
test -s "$att/probe.py"
cat >"$out/full.py" <<'PY'
import sys,json,hashlib,inspect,importlib,gzip,csv,math
from pathlib import Path
from types import SimpleNamespace
def choose(name,q,b,hidden,conf):
    if name=="control": return q
    if name=="bf_full": return b
    # Match the BF selection size and overlap with Q on this branch's own state.
    common=set(q)&set(b)
    available=sorted(set(hidden)-set(q),key=lambda j:(j in b,-conf[j],j))
    return sorted(common|set(available[:len(b)-len(common)]))
if sys.argv[1]=="demo":
    for q,b in [([0],[1]),([0,1],[1,2,3]),([0,1],[1]),([2],[2])]:
        for name in ("control","bf_full","other_full"):
            pos=choose(name,q,b,list(range(5)),[.8,.7,.6,.5,.4])
            print(name,q,b,"=>",pos,"K4/V4",["abcde"[j] for j in pos])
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
        scores=prob[0].tolist()
        chosen=choose(run["name"],q,b,hidden,scores)
        assert len(chosen)==len(b) and set(chosen)<=set(hidden)
        if q!=b:
            run["different"]+=1
            run["count_change"]+=int(len(q)!=len(b))
            run["clean"]+=int(len(q)==len(b) and all(int(ids[0,j])==int(bt[0,j]) for j in set(q)^set(b)))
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
arms=("control","bf_full","other_full")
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
                    if name!="control":assert Path(r["trace_file"]).is_file()
        print(m,"BF16",bf,"K4/V4",good)
        assert (bf,good)==(58,48 if m==modes[0] else 49)
    print("CPU OK | 90 x 2 | native b32 t=.9 cap=16384 | unchanged archives")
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
        for a,b in (("bf_full","control"),("other_full","control"),("bf_full","other_full")):
            wins=[r["id"] for r in g if r[a+"_correct"]>r[b+"_correct"]]
            lost=[r["id"] for r in g if r[a+"_correct"]<r[b+"_correct"]]
            m=len(wins)+len(lost)
            pv=min(1.,2*sum(math.comb(m,j) for j in range(min(len(wins),len(lost))+1))/2**m)
            lines.append(f"{a} vs {b}: wins={wins} losses={lost} McNemar p={pv:.5g}")
        losses=[r for r in g if r["bf_correct"] and not r["control_correct"]]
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
                run=dict(name=name,start=-1,step=-1,tokens_by_pos={},different=0,count_change=0,clean=0,changed=0,distinct=0,bf_calls=0)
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
                    stats={k:run[k] for k in ("different","count_change","clean","changed","distinct","bf_calls")})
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
cat >"$out/switch.py" <<'PY'
import os,sys,signal,time,fcntl,shutil
from pathlib import Path
old,att,py,out=map(Path,sys.argv[1:])
def args(pid):
    proc=Path("/proc")/str(pid)
    try:
        if proc.stat().st_uid==os.getuid():
            return (proc/"cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
    except OSError:pass
    return []
def match(pid):
    v=args(pid)
    if len(v)!=6 or v[:2]!=[str(py),"-u"] or v[3:]!=[str(old),str(att),"run"]:return False
    return Path(v[2])==old/"run90.py" or Path(v[2]) in old.glob("history_resume_*/history.py")
def signal_one(pid,original):
    fd=os.pidfd_open(pid)
    try:
        if args(pid)!=original:raise RuntimeError("PID changed")
        signal.pidfd_send_signal(fd,signal.SIGTERM)
    finally:os.close(fd)
def acquired():
    try:fcntl.flock(7,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
    except BlockingIOError:return False
if not acquired():
    workers=[int(x.name) for x in Path("/proc").glob("[0-9]*") if match(x.name)]
    if len(workers)==1:
        pid=workers[0]
        original=args(pid)
        assert match(pid)
        files=set(old.glob("[0-9]*_*.json"))
        print("Waiting for next saved branch",pid,flush=True)
        while args(pid)==original and not (set(old.glob("[0-9]*_*.json"))-files):time.sleep(.4)
        if args(pid)==original:signal_one(pid,original)
    elif not workers:
        v=args(3695907)
        expected=["bash","-s","--",str(py),str(old),str(att),str(old/"history_resume_6X1mJD")]
        if v!=expected:raise RuntimeError("Unknown old queue, nothing stopped")
        signal_one(3695907,expected)
    else:raise RuntimeError("Multiple workers")
    for _ in range(90):
        if acquired():break
        time.sleep(1)
    else:raise RuntimeError("Old lock not released")
assert not any(match(x.name) for x in Path("/proc").glob("[0-9]*"))
for name in ("summary.txt","per_id.csv"):
    if (old/name).is_file() and not (out/("old_"+name)).exists():shutil.copy2(old/name,out/("old_"+name))
print("Old queue inactive. Original files retained.",flush=True)
PY
CUDA_VISIBLE_DEVICES="" "$py" "$out/full.py" "$out" "$att" check
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" "$old" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
old=$4
exec 7>>"$old/queue.lock"
"$py" "$out/switch.py" "$old" "$att" "$py" "$out"
flock -n 7 || exit 1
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
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/full.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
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
echo "PID=$! | log=$log | results=$out"
)

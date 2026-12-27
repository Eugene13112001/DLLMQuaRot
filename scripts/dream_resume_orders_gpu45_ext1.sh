(
(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
out="$base/dream_aime90_forced_digit_order_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -s "$out/run90.py"
test -s "$out/per_id.csv"
test -s "$att/probe.py"
test -x "$py"
exec 7>>"$out/history_switch.lock"
flock -n 7 || { echo "Очередь истории уже активна: $out"; exit 0; }
if [[ -f "$out/history_v1/FINISHED" ]]; then cat "$out/history_v1/FINISHED"; exit 0; fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
mkdir -p "$out/history_v1" "$HOME/.cache/dream_aime/gpu_locks"
work=$(mktemp -d "$out/history_resume_XXXXXX")
df -hP "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Уже запущено: $out"; exit 0; }
cp "$out/history_resume_GF3Hi2/history.py" "$work/history.py"
cp "$out/run90.py" "$out/per_id.csv" "$out/summary.txt" "$work/"
CUDA_VISIBLE_DEVICES="" "$py" "$work/history.py" "$out" "$att" check
log=$(mktemp "$out/queue_history_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" "$work" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
work=$4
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
      attempt=$(mktemp "$out/attempt_history_XXXXXX.log")
      echo "$(date -Is) GPU=$idx UUID=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$work/history.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
        cat "$out/history_v1/FINISHED"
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
echo "PID=$! | log=$log | work=$work"
echo "История: $out/history_v1"
)
r1=$?
(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_native_bf16_v1"
out="$base/dream_aime90_bf16_quant_first_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Очередь уже активна: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { cat "$out/summary.txt"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
cat >"$out/run90.py" <<'PY'
import sys, gzip, json, os, inspect, importlib
from pathlib import Path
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


def leader(take, masked, scores):
    selected = p.ids_where(take)
    if len(selected)!=1:
        return None
    i=selected[0]
    active=scores[0][masked[0]].tolist()
    if len(active)<2 or max(active)>=.9 or active.count(max(active))!=1:
        return None
    return i if float(scores[0,i])==max(active) else None

def candidate_event(take,args,check_q,start,step,n,block,tok,run):
    masked,ids,prob=args[1:4]
    if step>=31 or int(take.sum())!=1:
        return None
    b=leader(take,masked,prob)
    if b is None:
        return None
    run["eligible"]+=1
    qt,qp,qs=check_q()
    a=leader(qs,masked,qp)
    if a is None or a==b or int(qt[0,a]) not in run["digits"]:
        return None
    if any(int(qt[0,j])!=int(ids[0,j]) for j in (a,b)):
        return None
    if int(ids[0,b]) in tok.all_special_ids:
        return None
    origin=start-n
    if not (0<=origin+a<run["length"] and 0<=origin+b<run["length"]):
        return None
    hidden=p.ids_where(masked)
    scores=prob[0].tolist()
    others=[j for j in hidden if j not in (a,b) and 0<=origin+j<run["length"]
            and int(ids[0,j]) not in tok.all_special_ids]
    other=max(others,key=scores.__getitem__,default=None)
    return dict(start=start,step=step,state=block[0].tolist(),origin=origin,
                a=a,b=b,other=other,positions=[origin+j for j in hidden],
                q_ids=qt[0].tolist(),bf_ids=ids[0].tolist(),
                q_conf=qp[0].tolist(),bf_conf=scores,
                q_digit=tok.decode([int(ids[0,a])]),bf_choice=tok.decode([int(ids[0,b])]),
                other_token=tok.decode([int(ids[0,other])]) if other is not None else None)

def trace_step(take,args,block,logits,check_q,start,step,n,tok,run):
    masked,ids,prob=args[1:4]
    if not run["seen"]:
        if step==0:
            run["frames"]=[]
        run["frames"].append((ids[0].clone(),prob[0].clone(),logits[0].detach().clone()))
        # Hash all earlier commitments, including simultaneous transfers.
        if run["name"]=="control":
            event=candidate_event(take,args,check_q,start,step,n,block,tok,run)
        else:
            event=run["event"] if (start,step)==(run["event"]["start"],run["event"]["step"]) else None
        if event is None:
            run["prefix"].update(json.dumps([start,step,p.ids_where(take),ids[take].tolist()]).encode())
            return take
        a=event["a"]
        assert block[0].tolist()==event["state"] and p.ids_where(take)==[event["b"]]
        assert ids[0].tolist()==event["bf_ids"] and prob[0].tolist()==event["bf_conf"]
        if run["name"]=="control":
            event["prefix_sha"]=run["prefix"].hexdigest()
        assert event["prefix_sha"]==run["prefix"].hexdigest()
        run["prior"]=[]
        for t,(ii,pp,ll) in enumerate(run.pop("frames")):
            record={"step1":t+1}
            for label,pos in (("digit",a),("bf",event["b"]),("other",event["other"])):
                if pos is None: continue
                dist=ll[pos].float().softmax(-1)
                record[label]=dict(top_id=int(ii[pos]),top=tok.decode([int(ii[pos])]),
                    confidence=float(pp[pos]),p_event=float(dist[event["bf_ids"][pos]]),
                    p_digits=dist[run["digits"]].tolist(),entropy=float(torch.special.entr(dist).sum()))
            run["prior"].append(record)
        run.update(event=event,seen=True)
        j={"control":event["b"],"quant_first":a,"other_first":event["other"]}[run["name"]]
        assert j is not None and masked[0,j]
        take=torch.zeros_like(take)
        take[0,j]=True
    ev=run["event"]
    a=ev["a"]
    if start==ev["start"] and masked[0,a]:
        dist=logits[0,a].float().softmax(-1)
        run["history"].append(dict(step1=step+1,top=tok.decode([int(ids[0,a])]),
            top_id=int(ids[0,a]),fixed=bool(take[0,a]),p_digits=dist[run["digits"]].tolist(),
            commits=[[start-n+i,int(ids[0,i])] for i in p.ids_where(take)]))
    return take

# Preserve the archived cache implementation, native sampler and answer parser.
source = inspect.getsource(p.replay)
def replace_section(a,b,new):
    global source
    assert source.count(a)==1 and source.count(b)==1, (a,b)
    left = source.index(a)
    right = source.index(b,left)
    source = source[:left]+new+source[right:]

replace_section("        positions=[p for p in range","    select=gen._select_transfer_index",
"""        def check_q():
            bf=native(block,**qkw).logits
            return decision(diagnostic,bf,block,mask,step)
        latest=(block,result.logits,check_q)
        return result

""")
replace_section("        if latest is not None","    model.forward=observe",
"""        take=trace_step(take,args,*latest,active_start,step,n,tok,branch)
        commits.append([active_start-n,step+1,ids_where(take & args[1])])
        intervened=branch["seen"] and branch["name"]!="control"
        return take
    generator=gen
    diagnostic=SimpleNamespace(**vars(gen))
""")
replace_section("    if branch is None:\n        assert int(res.nfe)", "    after=item[",
"""    if branch["name"]=="control":
        assert tokens==expected, "Control differs from archived token sequence"
        assert int(res.nfe)==item["nfe"]
    else:
        assert intervened and branch["history"][-1]["fixed"]
    branch["tokens"]=tokens
""")
scope=dict(vars(p),trace_step=trace_step,SimpleNamespace=SimpleNamespace)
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
    path=p.KV/f"bf16_{i}.json"
    item=p.read(path)
    item["after_think"]=k["meta"]["after_think"]
    assert item["nfe"]==q["bf16_nfe"] and len(item["token_ids"])==q["bf16_tokens"]
    c=dict(id=i,mode=mode,gold=q["accepted_answers"],query_offsets=[],bf_correct=int(q["bf16_correct"]))
    c["quant_correct"]=int(q["qumix_correct"] if mode==modes[0] else p.answer(tok.decode(k["token_ids"],skip_special_tokens=True),item["after_think"]) in c["gold"])
    return c,item,prompt,path
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
digits=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
assert all(len(x)==1 for x in digits)
digits=[x[0] for x in digits]
assert len(set(digits))==10
signature=hashlib.sha256(Path(__file__).read_bytes()+source.encode()+Path(p.__file__).read_bytes()+cal.encode()+policy_sha.encode()).hexdigest()
if sys.argv[3]=="check":
    for mode in modes:
        for i in ids:
            c,item,prompt,path=inputs(i,mode)
            assert item["token_ids"] and c["gold"]
    print("CPU OK | 90 x 2 | threshold .9 | cap 16384 | pilot 62 excluded from estimates")
    sys.exit(0)

def interval(k,n):
    if not n:
        return "—"
    z=1.959964
    center=(k+z*z/2)/(n+z*z)
    half=z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return f"{k}/{n} ({100*k/n:.1f}%, Wilson 95% {100*max(0,center-half):.1f}–{100*min(1,center+half):.1f}%)"

def report(rows):
    tmp=out/"per_id.tmp"
    with tmp.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/"per_id.csv")
    lines=[f"Готово {len(rows)}/180 | ID 62 исключён из оценок | первый строгий случай на задачу и метод"]
    for mode in modes:
        g=[r for r in rows if r["mode"]==mode and r["id"]!=62]
        if not g:
            continue
        hits=[r for r in g if r["event"]]
        lines.append(f"{mode} | есть перестановка {interval(len(hits),len(g))}")
        for key in ["quant_first","other_first"]:
            pairs=[r for r in hits if r[key+"_correct"] is not None]
            changed=[r for r in pairs if r[key+"_changed"]]
            wins=[r["id"] for r in pairs if r[key+"_correct"]>r["control_correct"]]
            losses=[r["id"] for r in pairs if r[key+"_correct"]<r["control_correct"]]
            m=len(wins)+len(losses)
            pv=min(1.,2*sum(math.comb(m,j) for j in range(min(len(wins),len(losses))+1))/2**m)
            lines.append(f"{key} | смена токена при фиксации {interval(len(changed),len(pairs))} | исправлено {wins} | испорчено {losses} | McNemar p={pv:.5g}")
            lines.append(f"Смена токена и исправление вместе: {[r['id'] for r in changed if r[key+'_correct']>r['control_correct']]}")
        matched=[r for r in hits if r["other_first_correct"] is not None]
        only_bf=sum(r["quant_first_correct"]>r["other_first_correct"] for r in matched)
        only_other=sum(r["quant_first_correct"]<r["other_first_correct"] for r in matched)
        lines.append(f"Обе альтернативы доступны у {len(matched)} | верна только Quant-first {only_bf} | только другая {only_other}")
        for label,valid in [("потери",0),("оба верны",1)]:
            group=[r for r in g if r["bf_correct"] and r["quant_correct"]==valid]
            lines.append(f"{label} | перестановка {interval(sum(r['event'] for r in group),len(group))}")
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
        fingerprint=p.digest(path.read_bytes()+prompt.encode()+signature.encode()+json.dumps(c,sort_keys=True).encode())
        row=dict(id=i,mode=mode,bf_correct=c["bf_correct"],quant_correct=c["quant_correct"],source=str(path),pilot=int(i==62))
        event=None
        for name in ("control","quant_first","other_first"):
            dest=out/f"{i}_{mode}_{name}.json"
            row.update({name+"_"+k:None for k in ("pred","correct","length","nfe","changed","token","file")})
            if name!="control" and (event is None or (name=="other_first" and event["other"] is None)):
                continue
            if not dest.exists():
                print("Starting",i,mode,name,flush=True)
                run=dict(name=name,start=-1,step=-1,event=event,seen=False,history=[],
                         digits=digits,prefix=hashlib.sha256(),eligible=0,pilot=i==62,
                         length=len(item["token_ids"]))
                _,_,result=scope["replay"](model,tok,gen,c,policy["policy"],qm,params,(item,prompt),branch=run)
                result.update(id=i,mode=mode,name=name,fingerprint=fingerprint,event=run["event"],
                              token_ids=run["tokens"],text=tok.decode(run["tokens"],skip_special_tokens=True),
                              prior=run.get("prior",[]),eligible=run["eligible"],history=run["history"],gold=c["gold"],source=str(path))
                save(dest,result)
            r=p.read(dest)
            assert r["fingerprint"]==fingerprint and (r["id"],r["mode"],r["name"])==(i,mode,name)
            if name=="control":
                event=r["event"]
                assert r["token_ids"]==item["token_ids"]
                row.update(event=int(event is not None),position=None,step1=None,digit=None,
                           bf_choice=None,quant_first_token_at_event=None,other_token_at_event=None)
                if event:
                    row.update(position=event["origin"]+event["a"],step1=event["step"]+1,
                               digit=event["q_digit"],quant_first_token_at_event=event["q_digit"],bf_choice=event["bf_choice"],
                               other_token_at_event=event["other_token"])
                assert int(r["correct"])==c["bf_correct"]
            assert r["event"]==event
            for key in ("pred","correct","length","nfe"):
                row[name+"_"+key]=r[key]
            if event:
                last=r["history"][-1]
                assert last["fixed"]
                if name=="quant_first": assert len(r["history"])==1 and last["top_id"]==event["q_ids"][event["a"]]
                row[name+"_token"]=last["top"]
                if name=="control":
                    control_digit_id=last["top_id"]
                row[name+"_changed"]=int(last["top_id"]!=control_digit_id)
        rows.append(row)
        report(rows)
        print(f"Verified {len(rows)}/180",i,mode,"event",row["event"],"answers",
              row["control_pred"],row["quant_first_pred"],row["other_first_pred"],flush=True)
assert len(rows)==180
(out/"FINISHED").write_text("180/180\n")
PY
CUDA_VISIBLE_DEVICES="" "$py" "$out/run90.py" "$out" "$att" check
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
while :; do
  if (( $(df -Pk "$out" | awk 'END{print $4}') < 1048576 )); then echo "Low disk space, waiting"; sleep 60; continue; fi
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
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/run90.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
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
echo "BF16 AIME 90 PID=$! | log=$log | results=$out"
)
r2=$?
echo "Коды подготовки K4/V4=$r1 BF16=$r2"
exit $((r1 || r2))
)

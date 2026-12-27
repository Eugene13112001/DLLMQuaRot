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
cat >"$work/history.py" <<'PY'
import sys, os, hashlib, csv, json, shutil
from pathlib import Path

root=Path(sys.argv[1])
original=root/"run90.py"
work=Path(__file__).resolve().parent
hist=root/"history_v1"
program=original.read_text()

def insert(old,new):
    global program
    if program.count(old)!=1:
        raise RuntimeError("Unexpected run90.py: "+old)
    program=program.replace(old,new)

class ReachedEvent(Exception):
    pass

def save_history(run,tok):
    e=run["event"]
    a=e["a"]
    frames=run.pop("frames")
    assert len(frames)==e["step"]+1
    timeline=[]
    for index,(candidates,confidence,masked,logits) in enumerate(frames):
        assert bool(masked[a])
        token=int(candidates[a])
        scores=logits[a].float()
        logp=scores.log_softmax(-1)
        probs=logp.exp()
        active=masked.nonzero().flatten().tolist()
        timeline.append(dict(step1=index+1,top_id=token,top=tok.decode([token]),
            confidence=float(confidence[a]),top_p=float(probs[token]),
            p_digits=probs[run["digits"]].tolist(),p_event_token=float(probs[e["q_ids"][a]]),
            entropy_nats=float(-torch.special.xlogy(probs,probs).sum()),
            masked=active,candidate_ids=candidates[active].tolist(),
            candidate_confidence=confidence[active].tolist()))
    assert timeline[-1]["top_id"]==e["q_ids"][a]
    assert timeline[-1]["confidence"]==e["q_conf"][a]
    streak=1
    for prev in reversed(timeline[:-1]):
        if prev["top_id"]!=timeline[-1]["top_id"]:
            break
        streak+=1
    features=dict(streak=streak,new_top=None,top_conf_jump_pp=None,
                  event_token_jump_pp=None,entropy_delta_nats=None)
    if len(timeline)>1:
        prev,cur=timeline[-2:]
        features.update(new_top=int(streak==1),
            top_conf_jump_pp=100*(cur["confidence"]-prev["confidence"]),
            event_token_jump_pp=100*(cur["p_event_token"]-prev["p_event_token"]),
            entropy_delta_nats=cur["entropy_nats"]-prev["entropy_nats"])
    return dict(id=i,mode=mode,fingerprint=fingerprint,event=e,steps=timeline,features=features)

def with_history(take,args,block,logits,check_bf,start,step,n,tok,run):
    if run["seen"]:
        return trace_step(take,args,block,logits,check_bf,start,step,n,tok,run)
    if step==0:
        run["frames"]=[]
    masked,candidates,confidence=args[1:4]
    assert len(run["frames"])==step
    run["frames"].append((candidates[0].detach().clone(),confidence[0].detach().clone(),
                          masked[0].detach().clone(),logits[0].detach().clone()))
    result=trace_step(take,args,block,logits,check_bf,start,step,n,tok,run)
    if run["seen"]:
        run["record"]=save_history(run,tok)
        if run.get("backfill"):
            raise ReachedEvent
    return result

def ensure_history(control):
    e=control["event"]
    if e is None:
        return
    target=hist/f"{i}_{mode}.json"
    if not target.exists():
        print("Replaying prefix only",i,mode,flush=True)
        replay_run=dict(name="bf_first",start=-1,step=-1,event=e,seen=False,history=[],
                        digits=digits,prefix=hashlib.sha256(),eligible=0,pilot=i==62,
                        length=len(item["token_ids"]),backfill=True)
        try:
            scope["replay"](model,tok,gen,c,policy["policy"],qm,params,(item,prompt),branch=replay_run)
        except ReachedEvent:
            save(target,replay_run["record"])
        else:
            raise RuntimeError("Event not reproduced")
    data=p.read(target)
    assert data["fingerprint"]==fingerprint and data["event"]==e
    assert len(data["steps"])==e["step"]+1
    feature_rows.append(dict(id=i,mode=mode,position=e["origin"]+e["a"],step1=e["step"]+1,
                             **data["features"],history_file=str(target)))
    tmp=hist/"features.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=feature_rows[0])
        writer.writeheader()
        writer.writerows(feature_rows)
    tmp.replace(hist/"features.csv")
    print("History",i,mode,len(data["steps"]),data["features"],flush=True)

def validate_existing():
    if shutil.disk_usage(root).free<256*1024**2:
        raise RuntimeError("Less than 256 MiB free on /data")
    known={}
    for mode_name in modes:
        for task in ids:
            case,record,text,path=inputs(task,mode_name)
            assert record["token_ids"] and case["gold"]
            stamp=p.digest(path.read_bytes()+text.encode()+signature.encode())
            for arm in ("control","bf_first","other_first"):
                dest=root/f"{task}_{mode_name}_{arm}.json"
                if not dest.exists():
                    continue
                data=p.read(dest)
                assert (data["id"],data["mode"],data["name"],data["fingerprint"])==(task,mode_name,arm,stamp),dest
                if arm=="control":
                    assert data["token_ids"]==record["token_ids"],dest
                    event=data["event"]
                else:
                    assert (root/f"{task}_{mode_name}_control.json").exists()
                    assert data["event"]==p.read(root/f"{task}_{mode_name}_control.json")["event"]
                known[dest.name]=p.digest(dest.read_bytes())
    save(work/"completed_before.json",known)
    print("Checked existing branches:",len(known),flush=True)

def finish_history():
    known=p.read(work/"completed_before.json")
    for filename,digest in known.items():
        assert p.digest((root/filename).read_bytes())==digest,filename
    assert len(feature_rows)==sum(row["event"] for row in rows)
    msg=f"180/180 | histories {len(feature_rows)} | old files verified {len(known)}"
    (hist/"FINISHED").write_text(msg+"\n")
    print(msg,flush=True)

feature_rows=[]
# The base decoder and its fingerprint remain unchanged. Version the observer separately.
insert('hashlib.sha256(Path(__file__).read_bytes()+source.encode()', 'hashlib.sha256(original.read_bytes()+source.encode()')
insert('scope=dict(vars(p),trace_step=trace_step,','scope=dict(vars(p),trace_step=with_history,')
insert('(out/"replay90.py").write_text(source)','(work/"replay90.py").write_text(source)')
insert('if sys.argv[3]=="check":','if sys.argv[3]=="check":\n    validate_existing()')
insert('                save(dest,result)', '''                save(dest,result)
                if name=="control" and run["event"] is not None:
                    save(hist/f"{i}_{mode}.json",run["record"])
                run.pop("frames",None)''')
insert('                event=r["event"]','                event=r["event"]\n                ensure_history(r)')
insert('        report(rows)','        if len(rows)>=previous_count:\n            report(rows)')
program+="\nfinish_history()\n"
with (root/"per_id.csv").open(encoding="utf-8-sig") as f:
    previous_count=len(list(csv.DictReader(f)))
(work/"instrumented.py").write_text(program)
exec(compile(program,str(work/"instrumented.py"),"exec"),globals())
PY
cat >"$work/switch.py" <<'PY'
import os,sys,signal,time,fcntl,json,hashlib,shutil
from pathlib import Path
out,work,py,att=map(Path,sys.argv[1:])
expected=[str(py),"-u",str(out/"run90.py"),str(out),str(att),"run"]
def args(pid):
    proc=Path("/proc")/str(pid)
    if proc.stat().st_uid!=os.getuid():
        return []
    return (proc/"cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
def workers():
    result=[]
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if args(proc.name)==expected:
                result.append(int(proc.name))
        except (OSError,ValueError):
            continue
    return result
def locked():
    try:
        fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
if not locked():
    matches=workers()
    if len(matches)!=1:
        raise RuntimeError("Queue busy without a unique matching run90.py worker; no process stopped")
    pid=matches[0]
    fd=os.pidfd_open(pid)
    if args(pid)!=expected:
        raise RuntimeError("Worker changed")
    print("Waiting for next atomic branch save, PID",pid,flush=True)
    initial=set(out.glob("[0-9]*_*.json"))
    while True:
        if locked():
            break
        if set(out.glob("[0-9]*_*.json"))-initial:
            try:
                if args(pid)==expected:
                    signal.pidfd_send_signal(fd,signal.SIGTERM)
                    print("Previous branch saved, stopping old worker",pid,flush=True)
            except ProcessLookupError:
                pass
            break
        try:
            if args(pid)!=expected:
                break
        except FileNotFoundError:
            break
        time.sleep(0.5)
    os.close(fd)
    for _ in range(120):
        if locked():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Old queue still owns lock; no duplicate launched")
assert not workers()
for name in ("run90.py","per_id.csv","summary.txt"):
    if (out/name).is_file():
        shutil.copy2(out/name,work/name)
print("Exclusive queue lock acquired",flush=True)
PY
"$py" -m py_compile "$work/history.py" "$work/switch.py"
CUDA_VISIBLE_DEVICES="" "$py" "$work/history.py" "$out" "$att" check
log=$(mktemp "$out/queue_history_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" "$work" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
work=$4
exec 9>>"$out/queue.lock"
"$py" "$work/switch.py" "$out" "$work" "$py" "$att"
flock -n 9 || exit 1
CUDA_VISIBLE_DEVICES="" "$py" "$work/history.py" "$out" "$att" check
while :; do
  while IFS=, read -r uuid free mode; do
    uuid=${uuid//[[:space:]]/}
    free=${free//[[:space:]]/}
    mode=${mode//[[:space:]]/}
    [[ "$mode" == Default && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=63*2**30'; then
      attempt=$(mktemp "$out/attempt_history_XXXXXX.log")
      echo "$(date -Is) GPU=$uuid | $attempt"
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
  done < <(nvidia-smi --query-gpu=uuid,memory.free,compute_mode --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Waiting for Default GPU with 64 GiB"
  sleep 60
done
QUEUE
echo "PID=$! | log=$log | work=$work"
echo "История: $out/history_v1"
)

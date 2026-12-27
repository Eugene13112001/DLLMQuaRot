(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Нужен evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
att="$base/dream_attention_commit_0db22f27bf38"
out="$base/dream_62_three_branches_k4v4_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
mkdir -p "$out" "$HOME/.cache/dream_aime/gpu_locks"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Очередь уже активна: $out"; exit 0; }
[[ ! -f "$out/FINISHED" ]] || { cat "$out/summary.txt"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$base/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$base/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$base/dream_qumix_b32_t09_g16384_holdout7_v1"
cat >"$out/run62.py" <<'PY'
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

def trace_step(take, args, block, logits, start, step, n, tok, branch, trace):
    masked, candidates, confidence = args[1:4]
    assert candidates.shape == take.shape == masked.shape == confidence.shape
    hidden = p.ids_where(masked)
    chosen = p.ids_where(take)
    origin = start-n
    ids = candidates[0].tolist()
    probs = confidence[0].tolist()
    positions = [origin+i for i in hidden]
    record = dict(block_abs0=start,step1=step+1,masked_gen0=positions,
                  candidate_ids=[ids[i] for i in hidden],
                  confidence=[probs[i] for i in hidden],
                  native_take_gen0=[origin+i for i in chosen])
    target = 39-origin
    if target in hidden:
        dist = logits[0,target].float().softmax(-1)
        record["digit"] = dict(top=tok.decode([ids[target]]),
            p0=float(dist[branch["zero"]]),p5=float(dist[branch["five"]]))
    event = (start,step)==(branch["start"],branch["step"])
    if event:
        assert not branch["seen"] and chosen==[target]
        assert block[0].tolist()==branch["state"]
        of = 36-origin
        assert of in hidden and ids[of]==branch["of"] and ids[target]==branch["zero"]
        assert max(probs[i] for i in hidden)<.9
        rank = sorted(hidden,key=lambda i:(-probs[i],i))
        assert rank[:2]==[target,of] and probs[target]>probs[of]
        other = next(i for i in rank if i not in (of,target)
                     and ids[i] not in tok.all_special_ids)
        pick = {"control":target,"of_first":of,"other_first":other}[branch["name"]]
        take = torch.zeros_like(take)
        take[0,pick] = True
        branch["seen"] = True
        branch["event"] = dict(step1=step+1, position=origin+pick,
            token=tok.decode([ids[pick]]),p_of=probs[of],p_zero=probs[target],
            other_position=origin+other,other_token=tok.decode([ids[other]]))
        record["event"] = branch["event"]
        branch["before"] = trace["hash"].hexdigest()
    selected = p.ids_where(take)
    record["committed"] = [dict(gen0=origin+i,token_id=ids[i],
        token=tok.decode([ids[i]]),p=probs[i]) for i in selected]
    if event or not branch["seen"]:
        trace["hash"].update(json.dumps({k:v for k,v in record.items()
            if k not in ("event","committed")},sort_keys=True).encode())
    if event:
        branch["input_hash"] = trace["hash"].hexdigest()
    if "digit" in record:
        branch["history"].append(dict(step1=step+1,**record["digit"],
                                      fixed=target in selected))
    trace["stream"].write(json.dumps(record,ensure_ascii=False)+"\n")
    return take

# Preserve the archived cache implementation, native sampler and answer parser.
source = inspect.getsource(p.replay)
def replace_section(a,b,new):
    global source
    assert source.count(a)==1 and source.count(b)==1, (a,b)
    left = source.index(a)
    right = source.index(b,left)
    source = source[:left]+new+source[right:]

replace_section("        positions=[p for p in range", "    select=gen._select_transfer_index",
"""        latest=(block,result.logits)
        return result

""")
replace_section("        if latest is not None", "    model.forward=observe",
"""        assert latest is not None
        take=trace_step(take,args,*latest,active_start,step,n,tok,branch,trace)
        intervened=branch["seen"] and branch["name"]!="control"
        return take
    generator=gen
""")
replace_section("    if branch is None:\n        assert int(res.nfe)", "    after=item[",
"""    assert branch["seen"]
    if branch["name"]=="control":
        assert tokens==expected, "Control differs from archived token sequence"
        assert int(res.nfe)==item["qumix_nfe" if is_qm else "nfe"]
    branch["tokens"]=tokens
""")
scope = dict(vars(p),trace_step=trace_step)
exec(compile(source,"replay62.py","exec"),scope)
(out/"replay62.py").write_text(source)
cases = []
policy_path = p.KV/"policy.json"
policy = p.read(policy_path)
assert policy["v_bits"]==4
ref = p.read(p.KV/"kvq_62.json")
prompt = ref["meta"]["prompt"]
cal = p.digest((p.QM/"calibration_k4v4.pt").read_bytes())
for mode,step in (("qumix_k4v4",4),("dllm_kvq_k4v4",5)):
    with gzip.open(att/f"62_{mode}.json.gz","rt") as f:
        archive = json.load(f)
    c = archive["case"]
    item = p.read(p.QM/"qumix_62.json") if mode=="qumix_k4v4" else ref
    assert c["mode"]==mode and int(c["id"])==62 and c["gold"]==[371]
    assert p.digest(prompt.encode())==c["prompt_sha"]
    assert p.digest(json.dumps(item["token_ids"],separators=(",",":")).encode())==c["token_sha"]
    if mode=="qumix_k4v4":
        assert item["calibration_sha256"]==cal
    else:
        assert item["meta"]["policy_hash"]==p.digest(policy_path.read_bytes())
    row, = [r for r in archive["states"] if r["query_gen0"]==39 and r["step1"]==step]
    assert row["q_take"]==[row["p"]] and row["bf_take"]==[row["p"]-3]
    cases.append((c,item,row))
conf = dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok = p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
def single(s):
    token, = tok.encode(s,add_special_tokens=False)
    return token
digits = dict(zero=single("0"),five=single("5"),of=single(" of"))
for c,item,row in cases:
    assert row["q_candidates"][row["p"]]==digits["zero"]
    assert row["q_candidates"][row["p"]-3]==digits["of"]
if sys.argv[3]=="check":
    print("CPU OK | ID 62 | 2 methods × 3 branches | gold 371")
    sys.exit(0)
model = p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
gen = importlib.import_module(type(model).__module__.rsplit(".",1)[0]+".generation_utils")
qm,params,sha = p.load_qumix()
assert sha==cal and not getattr(model.config,"use_sliding_window",False)
summary = []
for c,item,row in cases:
    for name in ("control","of_first","other_first"):
        stem = c["mode"]+"_"+name
        path = out/(stem+".json")
        log = out/(stem+".jsonl.gz")
        if not (path.exists() and log.exists()):
            print("Starting",stem,flush=True)
            branch = dict(name=name,start=row["start_abs0"],step=row["step1"]-1,
                          state=row["visible"],seen=False,history=[],**digits)
            tmp = out/(stem+".partial.gz")
            with gzip.open(tmp,"wt",encoding="utf-8") as f:
                scope["trace"] = dict(stream=f,hash=p.hashlib.sha256())
                _,_,result = scope["replay"](model,tok,gen,c,policy["policy"],qm,
                                            params,(item,prompt),branch=branch)
            ids = branch.pop("tokens")
            result.update(mode=c["mode"],branch=name,id=62,gold=c["gold"],
                event=branch["event"],digit_history=branch["history"],
                input_hash=branch["input_hash"],trace=str(log),token_ids=ids,
                text=tok.decode(ids,skip_special_tokens=True),digit39=tok.decode(ids[39:40]),
                local_text=tok.decode(ids[28:55]),source=str(att/f"62_{c['mode']}.json.gz"))
            if name=="control":
                assert result["correct"]==bool(c["correct"])
            else:
                assert result["input_hash"]==control["input_hash"], "Pre-intervention mismatch"
            tmp.replace(log)
            save(path,result)
        result = p.read(path)
        if name=="control":
            control=result
            assert result["token_ids"]==item["token_ids"]
        assert result["input_hash"]==control["input_hash"]
        brief={k:v for k,v in result.items() if k not in ("text","token_ids")}
        summary.append(brief)
        print(stem,brief["event"],"digit",brief["digit39"],"answer",brief["pred"],
              "correct",brief["correct"],"NFE",brief["nfe"],flush=True)
        save(out/"comparison.json",summary)
        (out/"summary.txt").write_text("\n".join(
            f"{r['mode']} {r['branch']} | digit={r['digit39']} | answer={r['pred']} | correct={r['correct']} | tokens={r['length']} | NFE={r['nfe']}"
            for r in summary)+"\n")
assert len(summary)==6
(out/"FINISHED").write_text("6/6\n")
PY
CUDA_VISIBLE_DEVICES="" "$py" "$out/run62.py" "$out" "$att" check
cat >"$out/pause.py" <<'PY'
import json, os, signal, sys
from pathlib import Path
out=Path(__file__).resolve().parent
ledger=out/"paused.json"
targets={898120:"dream_count_cases_quant_4c5f2f7cab45/probe.py",
         1616661:"dream_count_cases_quant_4c5f2f7cab45",
         1616686:"dream_count_cases_bf16_66f82d5d8b17",
         3019295:"dream_62_bf16_neighbours_v1"}
def identity(pid):
    proc=Path("/proc")/str(pid)
    if proc.stat().st_uid!=os.getuid():
        return None
    fields=(proc/"stat").read_text().rsplit(")",1)[1].split()
    args=(proc/"cmdline").read_bytes().decode(errors="replace").split("\0")
    return fields[19],fields[0],args,int(fields[1])
saved=json.loads(ledger.read_text()) if ledger.exists() else {}
def persist():
    tmp=ledger.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved,indent=2))
    tmp.replace(ledger)
if sys.argv[1]=="resume":
    for key,entry in list(saved.items()):
        try:
            pid=int(key)
            fd=os.pidfd_open(pid)
            current=identity(pid)
            if current and current[0]==entry["start"] and current[1]=="T":
                signal.pidfd_send_signal(fd,signal.SIGCONT)
                print("Возобновлён",pid)
            os.close(fd)
        except (FileNotFoundError,ProcessLookupError):
            pass
        del saved[key]
        persist()
    sys.exit()
assert hasattr(os,"pidfd_open") and hasattr(signal,"pidfd_send_signal")
def pause(pid,expected,parent=None):
    try:
        fd=os.pidfd_open(pid)
        current=identity(pid)
        if not current:
            return
        start,state,args,ppid=current
        if parent is not None and parent!=ppid:
            return
        if state in ("T","t","Z") or expected not in args:
            return
        if Path(args[0]).name not in ("bash","python","python3","python3.11"):
            return
        saved[str(pid)]=dict(start=start,path=expected)
        persist()
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        print("Пауза",pid,expected,flush=True)
        os.close(fd)
    except (ProcessLookupError,FileNotFoundError,PermissionError):
        return
for pid in (1616661,1616686,3019295,898120):
    pause(pid,str(out.parent/targets[pid]))
for proc in Path("/proc").glob("[0-9]*"):
    try:
        cur=identity(int(proc.name))
        if not cur:
            continue
        for folder in (targets[1616661],targets[1616686],targets[3019295]):
            for name in ("check.py","probe.py"):
                expected=str(out.parent/folder/name)
                if expected in cur[2]:
                    pause(int(proc.name),expected)
    except (ProcessLookupError,FileNotFoundError,PermissionError):
        pass
persist()
PY
"$py" -m py_compile "$out/pause.py"
cat >"$out/resume_others.sh" <<'SH'
set -eu
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]]
"$HOME/venvs/dreamreasoner-tom/bin/python" "$(dirname "$0")/pause.py" resume
SH
log=$(mktemp "$out/queue_XXXXXX.log")
nohup bash -s -- "$py" "$out" "$att" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
att=$3
trap 'rc=$?; if ((rc)); then bash "$out/resume_others.sh"; fi' EXIT
"$py" "$out/pause.py" pause
while :; do
  while IFS=, read -r uuid free mode; do
    uuid=${uuid//[[:space:]]/}
    free=${free//[[:space:]]/}
    mode=${mode//[[:space:]]/}
    [[ "$mode" == Default && "$free" =~ ^[0-9]+$ ]] && ((free>=65536)) || continue
    exec 8>>"$HOME/.cache/dream_aime/gpu_locks/$uuid.lock"
    flock -n 8 || { exec 8>&-; continue; }
    if CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1,device="cuda"); assert torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=63*2**30'; then
      attempt=$(mktemp "$out/attempt_XXXXXX.log")
      echo "$(date -Is) GPU=$uuid | $attempt"
      if CUDA_VISIBLE_DEVICES="$uuid" "$py" -u "$out/run62.py" "$out" "$att" run </dev/null >"$attempt" 2>&1; then
        cat "$out/summary.txt"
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
echo "ID 62 PID=$! | log=$log | results=$out"
echo "Вернуть остальные процессы: bash $out/resume_others.sh"
)

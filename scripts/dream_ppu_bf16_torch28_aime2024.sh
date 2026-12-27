(
set -euo pipefail
[[ $(hostname -s) == ali117197 && $(id -un) == evgeniystep ]] || { echo 'Нужен ali117197'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
old="$PWD/out/kivi_ppu_aime90/ec556204332efc7a1d2dfb01a9cc9f0511bb7761cbfb72e035f12e371c0b7ea0"
d="$PWD/out/dream_ppu_bf16_torch28_aime2024_v1"
name=bf28-aime24
mkdir -p "$d"
exec 9>>"$d/submit.lock"
flock -n 9 || exit 1
if [[ -f "$d/FINISHED" ]]; then cat "$d/summary.json"; exit 0; fi
jobs=$(squeue -h -u "$(id -un)" -n "$name" -o '%i')
if [[ -n $jobs ]]; then echo "Already queued $jobs"; exit 0; fi
for i in {60..89}; do test -s "$old/k4v4/bf16_$i.json" || { echo "Missing old BF16 $i"; exit 1; }; done
test -s "$old/code/blockkv/dream_dllm_kvq_aime.py"
cat >"$d/run.py" <<'PY'
import csv,importlib,sys,json,hashlib,os
from pathlib import Path
import torch,transformers
from blockkv.dream_dllm_kvq_aime import answer,read
from blockkv.dream_tom import REV
d,old=map(Path,sys.argv[1:])
def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False))
    tmp.replace(path)
assert torch.__version__.split("+")[0]=="2.8.0" and torch.cuda.device_count()==1
path=Path.home()/".cache/huggingface/hub/models--Dream-org--DreamReasoner-8B/snapshots"/REV
opts=dict(local_files_only=True,trust_remote_code=True)
tok=transformers.AutoTokenizer.from_pretrained(path,**opts)
model=transformers.AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,**opts).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit(".",1)[0]+".generation_utils")
env=dict(torch=torch.__version__,transformers=transformers.__version__,python=sys.version,revision=REV,
         image=os.environ["IMAGE_ID"],device=torch.cuda.get_device_name(0),attention=getattr(model.config,"_attn_implementation",None),
         script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
print(env)
@torch.inference_mode()
def generate(prompt):
    x=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    n=x.shape[1]
    native=model.forward
    select=gen._select_transfer_index
    steps=[]
    calls=0
    start=None
    def forward(block,**kw):
        nonlocal start,calls
        calls+=1
        start=int(kw["position_ids"][0,0])-n
        return native(block,**kw)
    def inspect(*args,**kw):
        take=select(*args,**kw)
        masked,ids,prob=args[1:4]
        pos=(take & masked)[0].nonzero().flatten().tolist()
        steps.append([start,[[start+j,int(ids[0,j]),float(prob[0,j])] for j in pos]])
        return take
    model.forward=forward
    gen._select_transfer_index=inspect
    try:
        seq=model.block_diffusion_generate(input_ids=x,block_length=32,max_new_tokens=16384,
             confidence_threshold=.9,temperature=0.,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        model.forward=native
        gen._select_transfer_index=select
    assert calls==seq.nfe
    ids=seq.sequences[0,n:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    end=next((j for j,t in enumerate(ids) if t in stops),len(ids))
    commits=[(j,t) for _,step in steps for j,t,_ in step if 0<=j<end]
    assert sorted(commits)==list(enumerate(ids[:end])), "commit trace mismatch"
    text=tok.decode(ids[:end],skip_special_tokens=True)
    return dict(token_ids=ids[:end],text=text,pred=answer(text,False),nfe=calls,eos=end<len(ids),
                prompt_ids=x[0].tolist(),steps=steps)
rows=[]
for i in range(60,90):
    src=old/"k4v4"/f"bf16_{i}.json"
    ref=read(src)
    m=ref["meta"]
    cfg=m["config"]
    assert m["year"]==2024 and m["id"]==i and cfg["revision"]==REV
    assert (cfg["block"],cfg["threshold"],cfg["cap"],cfg["temperature"])==(32,.9,16384,0)
    assert answer(ref["text"],False)==ref["pred"]
    dest=d/f"bf16_{i}.json"
    key=hashlib.sha256(src.read_bytes()+json.dumps(env,sort_keys=True).encode()).hexdigest()
    if not dest.exists():
        print("Starting",i)
        r=generate(m["prompt"])
        r.update(id=i,env=env,source=str(src),signature=key,prompt=m["prompt"],gold=m["gold"],correct=int(r["pred"] in m["gold"]))
        save(dest,r)
    r=read(dest)
    assert r["signature"]==key
    a,b=ref["token_ids"],r["token_ids"]
    j=next((k for k,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b))) if a!=b else None
    rows.append(dict(id=i,old_correct=int(ref["correct"]),new_correct=r["correct"],old_nfe=ref["nfe"],new_nfe=r["nfe"],
       old_tokens=len(a),new_tokens=len(b),old_pred=ref["pred"],new_pred=r["pred"],first_diff0=j,
       old_at_diff=a[j] if j is not None and j<len(a) else None,new_at_diff=b[j] if j is not None and j<len(b) else None,
       parallel_steps=sum(sum(0<=p<len(b) for p,_,_ in step)>1 for _,step in r["steps"]),source=str(src),result=str(dest)))
    with (d/"per_id.tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    (d/"per_id.tmp").replace(d/"per_id.csv")
    print("Verified",len(rows),"/30",i,"first_diff0",j,"pred",ref["pred"],r["pred"])
summary=dict(identical=sum(r["first_diff0"] is None for r in rows),fixed=[r["id"] for r in rows if r["new_correct"]>r["old_correct"]],
             lost=[r["id"] for r in rows if r["new_correct"]<r["old_correct"]])
for k in ("old","new"):
    total=lambda metric:sum(r[k+"_"+metric] for r in rows)
    summary[k]=dict(correct=total("correct"),mean_tokens=total("tokens")/30,mean_nfe=total("nfe")/30,tokens_per_nfe=total("tokens")/total("nfe"))
print(summary)
save(d/"summary.json",summary)
PY
cat >"$d/job.sh" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
d=$1
old=$2
exec 8>>"$d/worker.lock"
flock -n 8 || exit 1
img="${REGISTRY:?}/asllm:1.8.3-pytorch2.8.0-ubuntu24.04-sail1.7.0-cuda12.9-vllm0.11.0-sglang0.5.5-py312"
shopt -s nullglob
devices=()
for dev in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_sep /dev/alixpu_ppu* /dev/alixpu-caps/* /dev/alixpu-caps-imex-channels/*; do
  [[ ! -c "$dev" ]] || devices+=(--device "$dev")
done
(( ${#devices[@]} )) || exit 1
podman image exists "$img" || podman pull "$img"
image_id=$(podman image inspect --format '{{.Id}}' "$img")
podman run --rm --ipc host "${devices[@]}" -v "$HOME:$HOME" -e HOME="$HOME" -e IMAGE_ID="$image_id" \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" -e PYTHONPATH="$old/code" -e HF_HUB_OFFLINE=1 \
  -w "$old/code" "$img" python3 -u "$d/run.py" "$d" "$old"
touch "$d/FINISHED"
JOB
export REGISTRY="${REGISTRY:?}"
jid=$(sbatch --parsable -p labs-pool --gres=gpu:pool:1 --comment=ppu=whole --time=1-00:00:00 --cpus-per-task=2 --job-name="$name" --output="$d/%x-%j.log" "$d/job.sh" "$d" "$old")
echo "Slurm=$jid | $d | log=$d/$name-${jid%%;*}.log"
)

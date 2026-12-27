import fcntl
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import run as probe
import quant_runner as full
from reports import Reports

root=Path(sys.argv[1])
archive=Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1")
archive.mkdir(exist_ok=True,parents=True)
all_rows=full.read(root/"manifest.json")["rows"]
years=(2026,2025,2023,2022,2021,2020,2019)
tasks=[r for year in years for r in all_rows if r["year"]==year]
assert len(tasks)==len({r["id"] for r in tasks})==210
assert all(sum(r["year"]==year for r in tasks)==30 for year in years)
cal=probe.PILOT/"calibration.pt"
digest=hashlib.sha256(cal.read_bytes()).hexdigest()
assert digest=="ebef7df3b6be8a68fa0427c44cea37292b5e1504f882891b79c86881dbb16298"
after_values=set()
for i in range(60,90):
    saved=full.read(full.OUT/f"item_{i}.json")
    assert saved["calibration_sha256"]==digest and saved["revision"]==probe.REV
    after_values.add(saved["after_think"])
assert len(after_values)==1
after=after_values.pop()
p60=full.read(probe.PILOT/"item_60.json")["prompt"]
problem60=next(r["problem"] for r in all_rows if r["id"]==60)
assert p60.count(problem60)==1
prefix,suffix=p60.split(problem60)
resources=None

def load():
    global resources
    if resources is None:
        opts=dict(revision=probe.REV,trust_remote_code=True,local_files_only=True)
        tok=AutoTokenizer.from_pretrained(probe.MODEL,**opts)
        model=AutoModelForCausalLM.from_pretrained(probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
        params=torch.load(cal,map_location="cuda",weights_only=True)
        assert len(params)==len(model.model.layers)
        resources=model,tok,params
    return resources

def reference(row,prompt,path):
    model,tok,_=load()
    inputs=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.to(model.device)
    seq=model.block_diffusion_generate(input_ids=inputs,max_new_tokens=16384,block_length=32,
        temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    tokens=seq.sequences[0,inputs.shape[1]:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    end=next((j for j,t in enumerate(tokens) if t in stops),len(tokens))
    full.save(path,dict(id=row["id"],revision=probe.REV,prompt=prompt,token_ids=tokens[:end],
        gen_tokens=end,nfe=int(seq.nfe),eos=end<len(tokens),year=row["year"],gold=row["gold"]))

@contextmanager
def producer_slot():
    # The older archive worker owns this lock from before selecting a GPU to exit.
    with (archive/"queue.lock").open("a") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True

def checked_ref(row,prompt,path):
    ref=full.read(path)
    if (ref["id"],ref["revision"],ref["prompt"],ref["year"],ref["gold"])!=(
            row["id"],probe.REV,prompt,row["year"],row["gold"]):
        raise ValueError(f"Incompatible saved BF16 baseline: {path}")
    if len(ref["token_ids"])!=ref["gen_tokens"] or ref["nfe"]<=0:
        raise ValueError(f"Invalid BF16 length or NFE: {path}")
    return ref

def process(row):
    i=row["id"]
    prompt=prefix+row["problem"]+suffix
    dst=archive/str(row["year"])
    refs=dst/"bf16"
    refs.mkdir(parents=True,exist_ok=True)
    refpath=refs/f"item_{i}.json"
    bpath=dst/f"item_{i}.json"
    if not (refpath.exists() and bpath.exists()):
        with producer_slot() as own:
            if not own:
                return False
            with (dst/"queue.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not refpath.exists():
                    print("BF16 baseline",row["year"],i,flush=True)
                    reference(row,prompt,refpath)
                checked_ref(row,prompt,refpath)
                if not bpath.exists():
                    print("BF16 trajectory probes",row["year"],i,flush=True)
                    probe.OUT,probe.REFS=dst,refs
                    model,tok,params=load()
                    probe.run(model,tok,params,i)
    ref=checked_ref(row,prompt,refpath)
    bf=full.read(bpath)
    if (bf["id"],bf["prompt"],bf["revision"],bf["block"],bf["threshold"],bf["key_budget"],bf["value_bits"])!=(
            i,prompt,probe.REV,32,.9,1.5,2) or not bf["matches_reference"] or bf["token_ids"]!=ref["token_ids"]:
        raise ValueError(f"Invalid archive replay: {bpath}")
    qpath=root/f"qumix_{i}.json"
    if not qpath.exists():
        print("Full QuMix trajectory + probes",row["year"],i,flush=True)
        model,tok,params=load()
        b=dict(id=i,prompt=prompt,gold=row["gold"][0],pred=full.answer(bf["text"],after),
               tokens=ref["gen_tokens"],nfe=ref["nfe"])
        qm=full.generate(model,tok,params,b,after,digest)
        qm.update(year=row["year"],accepted_answers=row["gold"],probe_policy="every_native_block_v1",
                  prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        qm["qumix_correct"]=int(qm["qumix_pred"] in row["gold"])
        qm["bf16_correct"]=int(qm["bf16_pred"] in row["gold"])
        full.save(qpath,qm)
    qm=full.read(qpath)
    if (qm["id"],qm["year"],qm["accepted_answers"],qm["revision"],qm["calibration_sha256"],qm["after_think"],
        qm["block"],qm["threshold"],qm["probe_policy"],qm["prompt_sha256"])!=(
        i,row["year"],row["gold"],probe.REV,digest,after,32,.9,"every_native_block_v1",hashlib.sha256(prompt.encode()).hexdigest()):
        raise ValueError(f"Incompatible QuMix result: {qpath}")
    reports.add(row,ref,bf,qm,after,full.answer)
    return True

reports=Reports(root)
pending=list(tasks)
with torch.inference_mode():
    while pending:
        waiting=[]
        for row in pending:
            if process(row):
                reports.flush()
                print(f"Paired {len(reports.items)}/210 | {row['year']} {row['part']} #{row['number']}",flush=True)
            else:
                waiting.append(row)
        if waiting and len(waiting)==len(pending):
            print("Archive owns remaining BF16 inputs; releasing GPU and waiting",flush=True)
            sys.exit(75)
        pending=waiting
print("Verified all 210 paired tasks; pilot 2024 excluded.",flush=True)

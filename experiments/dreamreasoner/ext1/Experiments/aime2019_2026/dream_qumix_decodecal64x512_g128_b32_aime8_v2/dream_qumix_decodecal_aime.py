"""Run 240 paired AIME items using the archived all-block QuMix adapter."""
import hashlib
import sys
from pathlib import Path
import torch

OLD = Path("out/aime2019_2026/dream_qumix_b32_t09_g16384_holdout7_v1")
ARCH = Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1")
sys.path.insert(0,str(OLD.resolve()))
import run as probe
import quant_runner as full
from reports import Reports
from dream_qumix_decode_calibration import artifact, PROTOCOL


def catalogue():
    rows = [r for r in full.read(OLD/"manifest.json")["rows"] if 2019<=r["year"]<=2026]
    if len({r["id"] for r in rows})!=240 or any(sum(r["year"]==y for r in rows)!=30 for y in range(2019,2027)):
        raise ValueError("Invalid AIME manifest")
    example = next(r for r in rows if r["id"]==60 and r["year"]==2024)
    prefix,suffix=full.read(probe.PILOT/"item_60.json")["prompt"].split(example["problem"])
    after, = {full.read(full.OUT/f"item_{i}.json")["after_think"] for i in range(60,90)}
    return sorted(rows,key=lambda r:(r["year"]!=2024,r["year"],r["id"])),prefix,suffix,after


def baseline(model,tok,row,prompt,refs):
    i=row["id"]
    path=refs/f"item_{i}.json"
    meta=dict(id=i,prompt=prompt,revision=probe.REV,year=row["year"],gold=row["gold"])
    if path.exists():
        ref=full.read(path)
    else:
        old=ARCH/str(row["year"])/"bf16"/path.name
        if row["year"]==2024:
            pilot=full.read(probe.PILOT/path.name)
            saved=full.read(full.SRC/path.name)
            if not pilot["matches_reference"] or pilot["prompt"]!=prompt or pilot["revision"]!=probe.REV or pilot["gen_tokens"]!=saved["gen_tokens"]:
                raise ValueError(f"2024 BF16 reference mismatch: {i}")
            ref=dict(**meta,token_ids=pilot["token_ids"],gen_tokens=pilot["gen_tokens"],eos=saved["eos"],nfe=saved["nfe"])
        elif old.is_file():
            ref=full.read(old)
        else:
            ids=tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids.to(model.device)
            seq=model.block_diffusion_generate(input_ids=ids,max_new_tokens=16384,block_length=32,
                temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
            gen=seq.sequences[0,ids.shape[1]:].tolist()
            eos=model.config.eos_token_id
            stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
            end=next((j for j,t in enumerate(gen) if t in stops),len(gen))
            ref=dict(**meta,token_ids=gen[:end],gen_tokens=end,nfe=int(seq.nfe),eos=end<len(gen))
    if any(ref[k]!=v for k,v in meta.items()) or ref["nfe"]<=0 or len(ref["token_ids"])!=ref["gen_tokens"]:
        raise ValueError(f"Invalid baseline: {i}")
    if not path.exists(): full.save(path,ref)
    return ref


@torch.inference_mode()
def main(root):
    rows,prefix,suffix,after=catalogue()
    from transformers import AutoTokenizer,AutoModelForCausalLM
    opts=dict(revision=probe.REV,trust_remote_code=True,local_files_only=True)
    tok=AutoTokenizer.from_pretrained(probe.MODEL,**opts)
    model=AutoModelForCausalLM.from_pretrained(probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    params,digest=artifact(root,model,tok,probe.REV)
    print("Validated decode calibration SHA256",digest,flush=True)
    probe.REFS=root/"bf16"
    probe.OUT=root/"bf16_probes"
    for folder in (probe.REFS,probe.OUT): folder.mkdir(exist_ok=True)
    # The archived observer wrote a fixed label for the historical calibration.
    # Supply the calibration actually used before the atomic file write.
    def save_probe(path,obj):
        obj.update(calibration=PROTOCOL,calibration_sha256=digest)
        full.save(path,obj)
    probe.save=save_probe
    reports=Reports(root)
    for row in rows:
        i=row["id"]
        prompt=prefix+row["problem"]+suffix
        print("Processing",row["year"],i,flush=True)
        ref=baseline(model,tok,row,prompt,probe.REFS)
        bp=probe.OUT/f"item_{i}.json"
        if not bp.exists(): probe.run(model,tok,params,i)
        bf=full.read(bp)
        if bf["calibration_sha256"]!=digest or bf["prompt"]!=prompt or not bf["matches_reference"] or bf["token_ids"]!=ref["token_ids"]:
            raise ValueError(f"Invalid BF16 replay: {i}")
        dest=root/f"qumix_{i}.json"
        if not dest.exists():
            b=dict(id=i,prompt=prompt,gold=row["gold"][0],pred=full.answer(bf["text"],after),
                   tokens=ref["gen_tokens"],nfe=ref["nfe"])
            qm=full.generate(model,tok,params,b,after,digest)
            qm.update(year=row["year"],accepted_answers=row["gold"],calibration=PROTOCOL,
                      probe_policy="every_native_block_v1",prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            qm["qumix_correct"]=int(qm["qumix_pred"] in row["gold"])
            qm["bf16_correct"]=int(qm["bf16_pred"] in row["gold"])
            full.save(dest,qm)
        qm=full.read(dest)
        if (qm["id"],qm["year"],qm["revision"],qm["accepted_answers"],qm["after_think"],qm["prompt_sha256"],qm["calibration_sha256"])!=(
                i,row["year"],probe.REV,row["gold"],after,hashlib.sha256(prompt.encode()).hexdigest(),digest):
            raise ValueError(f"Incompatible QuMix result: {i}")
        reports.add(row,ref,bf,qm,after,full.answer)
        reports.flush()
        print(f"Paired {len(reports.items)}/240 | {row['year']} ID {i}",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--check":
        catalogue()
    else:
        main(Path(sys.argv[1]))

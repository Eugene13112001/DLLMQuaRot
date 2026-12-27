import json
from collections import Counter
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import sys
root=Path(sys.argv[1])
dest=root/"manifest.json"
archive_catalog=Path("out/diagnostics/dream_aime_1983_2026_qumix_all_blocks_v1/manifest.json")
if not dest.exists() and archive_catalog.exists():
    import shutil
    tmp=dest.with_suffix(".tmp")
    shutil.copyfile(archive_catalog,tmp)
    tmp.replace(dest)
if dest.exists():
    manifest=json.loads(dest.read_text())
else:
    archive="Pandores/aime-1983-2025"
    latest="math-ai/aime26"
    revisions={archive:"8836c8d579b5b303336c0ce12b91288ee2a8b0cf",latest:"79037aebdb6580008fb960d17cb21fd3099083e3"}
    catalog={}
    def add(year,part,number,problem,answers):
        if not problem or not problem.strip() or not answers:
            raise ValueError(f"Incomplete problem: {year} {part} {number}")
        key=(year,part,number)
        if key in catalog:
            raise ValueError(f"Duplicate archive key: {key}")
        catalog[key]=dict(year=year,part=part,number=number,problem=problem,gold=sorted(set(map(int,answers))))
    for r in load_dataset(archive,revision=revisions[archive],split="train"):
        y=int(r["year"])
        if y!=2024:
            add(y,r["part"] or "AIME",int(r["index"]),r["problem"],
                [r["answer"]]+(r["all_answers"] or []) if r["answer"] is not None else r["all_answers"])
    file=hf_hub_download(latest,"aime2026.jsonl",revision=revisions[latest],repo_type="dataset")
    for line in Path(file).read_text().splitlines():
        r=json.loads(line)
        i=int(r["id"])
        if not 1<=i<=30: raise ValueError(i)
        add(2026,"AIME I" if i<=15 else "AIME II",(i-1)%15+1,r["problem"],[r["answer"]])
    for i in range(60,90):
        r=json.loads(Path(f"out/aime2024/sdar8b_b32_bf16_t09_g16384/item_{i}.json").read_text())
        add(2024,"original",i,r["problem"],[r["gold"]])
    rows=[]
    for key,r in sorted(catalog.items()):
        r["id"]=r["number"] if r["year"]==2024 else len(rows)+1000
        rows.append(r)
    counts=Counter(r["year"] for r in rows)
    expected={y:15 if y<2000 else 30 for y in range(1983,2027)}
    if counts!=expected: raise ValueError(f"Unexpected coverage: {sorted(counts.items())}")
    manifest=dict(revisions=revisions,rows=rows)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,ensure_ascii=False))
    tmp.replace(dest)
assert manifest["revisions"]=={"Pandores/aime-1983-2025":"8836c8d579b5b303336c0ce12b91288ee2a8b0cf","math-ai/aime26":"79037aebdb6580008fb960d17cb21fd3099083e3"}
print("Archive:",len(manifest["rows"]),"tasks;",sorted(Counter(r["year"] for r in manifest["rows"]).items()),flush=True)

import csv,sys,zipfile,hashlib
from pathlib import Path
d=Path(sys.argv[1]);read=lambda n:list(csv.DictReader((d/(n+".csv")).open(encoding="utf-8-sig")))
r=read("inventory81");assert len(r)==1950 and len(read("pairs81"))==959
z={(a["ds"],a["id"],a["mode"]):a for a in read("per_id")};assert len(z)==1950
for x in r:
 v=z[x["ds"],x["id"],{"Q":"qumix_k4v4","K":"dllm_kvq_k4v4"}[x["quant"]]]
 assert (x["native"],x["h17"])==(v["native"],v["h17"])
a=read("ABE81");print("ABE no swaps",sum(not int(x["swaps"] or 0) for x in a),"legacy controls",sum(x["legacy"]=="1" and x["quant"]=="Q" for x in a))
for bench in ["AIME","Omni","MATH","LCB"]:
 v=[x for x in a if x["bench"]==bench];print(bench,len(v),len(set(x["idx"] for x in v)),"loops",sum("1" in (x["loop0"],x["loop1"]) for x in v))
files=[p for p in d.iterdir() if p.is_file() and ("81" in p.name or p.name in ("all_ids.csv","per_id.csv","trace_metrics.csv","analysis.py","runner.log","bf16.csv","errors.csv","diagnostic_errors.csv"))]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/"SHA256.txt";f.write_text("".join(sha(p)+"  "+p.name+chr(10) for p in files))
a=d.with_suffix(".zip")
with zipfile.ZipFile(a,"w",zipfile.ZIP_DEFLATED) as w:
 for p in files+[f]:w.write(p,p.name)
with zipfile.ZipFile(a) as w:assert w.testzip()==None
print("ZIP OK",a.name,sha(a))

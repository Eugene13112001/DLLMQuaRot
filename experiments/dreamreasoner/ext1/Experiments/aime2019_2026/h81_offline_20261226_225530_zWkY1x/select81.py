import csv,json,sys,hashlib,zipfile,glob
from pathlib import Path
from collections import Counter
O=Path(__file__).parent
def read(n):return list(csv.DictReader((O/(n+".csv")).open(encoding="utf-8-sig")))
def save(n,v):
 with (O/(n+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
  if v:
   w=csv.DictWriter(f,list(v[0]));w.writeheader();w.writerows(v)
R=read("all_ids");assert len(R)==975
sets=dict(aime83="AIME",math500="MATH",pilot20="Omni",new181="Omni",lcb175="LCB",pilot10="ExtraO",aime_extra="ExtraA")
cls=dict(zip("101 110 100 001 010 111 000 011".split(),"ABCDEFGH"))
rows=[];out=[];plans=[]
def log(*a):out.append(" ".join(map(str,a)));print(*a)
for i,r in enumerate(R):
 for p in "QK":
  bits=r["bf"]+r[p+"native"]+r[p+"h17"]
  g=cls.get(bits,"?")
  diff=int(r[p+"h17"])-int(r[p+"native"]) if r[p+"native"] and r[p+"h17"] else ""
  rows.append(dict(idx=i,bench=sets[r["group"]],ds=r["ds"],id=r["id"],question=r["question"],quant=p,group=g,bf=r["bf"],native=r[p+"native"],h17=r[p+"h17"],delta=diff,bf_origin=r["bf_origin"],legacy=r["legacy"],checks=r.get(p+"_checks"),swaps=r.get(p+"_swaps"),first=r.get(p+"_first_block"),length=r.get(p+"_length"),bf_len=r["bf_len"],loop0=r[p+"native_terminal"],loop1=r[p+"h17_terminal"]))
save("inventory81",rows)
main=[x for x in rows if not x["bench"].startswith("Extra")];assert len(main)==1918
save("unknown81",[x for x in rows if x["group"]=="?"])
log("bench Q/K A B C D E F G H ? | fixed spoiled incl missing BF")
for bench in ["AIME","Omni","MATH","LCB","All","ExtraA","ExtraO"]:
 for p in "QK":
  v=[x for x in (main if bench=="All" else rows) if x["quant"]==p and (bench=="All" or x["bench"]==bench)]
  c=Counter(x["group"] for x in v);log(bench,p,*[c[a] for a in "ABCDEFGH?"],"|",sum(x["delta"]==1 for x in v),sum(x["delta"]==-1 for x in v))
a=json.loads(next(Path.cwd().glob("dream_h64_pilot*/index.json")).read_bytes());sec=sum(x["seconds"] for x in a)/len(a)
log("H64 sec/run",round(sec,2),"N",len(a))
pairs=[]
for q,k in zip(main[::2],main[1::2]):
 assert q["idx"]==k["idx"] and q["quant"]=="Q" and k["quant"]=="K"
 pairs.append(dict(idx=q["idx"],bench=q["bench"],id=q["id"],question=q["question"],Q=q["group"],K=k["group"],dq=q["delta"],dk=k["delta"],bf=q["bf"]))
save("pairs81",pairs)
opp=[x for x in pairs if {x["dq"],x["dk"]}=={-1,1}];save("opposite81",opp)
log("opposite",len(opp),[(x["bench"],x["id"]) for x in opp])
for bench in ["AIME","Omni","MATH","LCB","All"]:
 v=[x for x in pairs if (bench=="All" or x["bench"]==bench) and "?" not in (x["Q"],x["K"])]
 log(bench,"paired",len(v),"both changed/same gain/same loss/opp",sum(abs(x["dq"]*x["dk"]) for x in v),sum(x["dq"]==x["dk"]==1 for x in v),sum(x["dq"]==x["dk"]==-1 for x in v),sum(x["dq"]*x["dk"]==-1 for x in v))
log("set pairs ids overlap runs MiB_1+2x6 checks swaps missing_metrics GPUh_proxy")
for name in ["A","B","E","ABE","ABDE","ABCDEF GH".replace(" ",""),"pairedABE","OPP"]:
 ids={x["idx"] for x in pairs if (x["Q"] in "ABE" or x["K"] in "ABE") and "?" not in (x["Q"],x["K"])} if name=="pairedABE" else {x["idx"] for x in opp if x["bf"]!=""}
 v=[x for x in main if (x["idx"] in ids if name in ("pairedABE","OPP") else x["group"] in name)]
 n=len(v);uids=set(x["idx"] for x in v);runs=2*n+len(uids)
 w=[x for x in v if x["checks"] and x["swaps"]];checks=sum(int(x["checks"]) for x in w);swaps=sum(int(x["swaps"]) for x in w)
 save(name+"81",v);log(name,n,len(uids),n-len(uids),runs,13*n,checks,swaps,n-len(w),round(runs*sec/3600,1))
 plans.append(dict(selection=name,rows=n,tasks=len(uids),both=n-len(uids),replays=runs,two_branch_runs=2*n,first_MiB=13*n,all_swaps_MiB=13*swaps,checks=checks,missing=n-len(w),proxy_hours=runs*sec/3600))
save("cost81",plans)
log("Origin",Counter(x["bf_origin"] for x in main if x["group"] in "ABE"))
log("Unknown",Counter((x["bf"]=="",x["native"]=="",x["h17"]=="") for x in main if x["group"]=="?"))
log("H17 vs native, no D. H48 preliminary. 4x32x4096 BF16 per state, 13 snapshots per fork. Proxy uses mean H64 seconds, no timing claims.")
(O/"report81.txt").write_text(chr(10).join(out))

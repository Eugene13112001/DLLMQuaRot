"""H168 final continuations. Run from repository root with Python 3.11+."""
from pathlib import Path
import collections, csv, gzip, hashlib, io, json, math, re, statistics, sys, zipfile
from fractions import Fraction

D = Path.home() / "Downloads"
OUT = Path("out/h168_final")
OUT.mkdir(parents=True, exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()
archive = Path(sys.argv[1]) if len(sys.argv)>1 else D/"H168_answers352.zip"
source = D/"DreamReasoner_H1_H82_20261227_110018_rlumTn.zip"
states = Path("out/h168_diagnostics/states.csv")
def table(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def boxed(s):
    if "</think>" not in s: return ""
    t=s.rsplit("</think>",1)[-1]
    matches=list(re.finditer(r"\\boxed\s*\{", t))
    if not matches: return ""
    start=matches[-1].end()
    depth=1
    for i in range(start,len(t)):
        depth += int(t[i]=="{")-int(t[i]=="}")
        if depth==0: return t[start:i].strip()
    raise ValueError("unclosed final box")

def norm(s):
    return "".join(str(s).replace(r"\,","").replace("^{2}","^2").split())

def exact(values):
    # All within-task observations change signs together. Ignore zero differences.
    v=[x for x in values if x]
    if not v: return 1.
    scale=math.lcm(*(x.denominator for x in v))
    x=[int(val*scale) for val in v]
    null=collections.Counter({0:1})
    for a in x:
        new=collections.Counter()
        for b,n in null.items():
            new[b+a]+=n
            new[b-a]+=n
        null=new
    return sum(n for t,n in null.items() if abs(t)>=abs(sum(x)))/2**len(x)

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    jobs=json.loads(gzip.decompress(z.read("input/jobs.json.gz")))
    assert len(jobs)==len({a["id"] for a in jobs})==88
    refs={a["uid"]:str(int(a["gold"])) for a in jobs if a["bench"]=="aime"}
    provenance={"archive":sha(archive.read_bytes()),"states":sha(states.read_bytes()),
                "source":z.read("source.sha256").decode().strip() if "source.sha256" in z.namelist() else sha(archive.read_bytes())}
    assert provenance["source"].startswith("01f2eba04da49066c9377681f05e1be6bdc0618a3b922ce611e355aef1cfde34")
    with zipfile.ZipFile(source) as s:
        for name in s.namelist():
            if "/h81_offline_20261226_225530_zWkY1x/" not in name or not name.endswith(("/math_plan.json","/omni_plan.json","/h45_plan.json")): continue
            b=s.read(name)
            provenance[name]=sha(b)
            plan=json.loads(b)
            for k,v in (plan.items() if isinstance(plan,dict) else ((v["id"],v) for v in plan)):
                uid=("math/" if name.endswith("/math_plan.json") else "omni/")+k
                if uid in {m["uid"] for m in jobs}:
                    assert refs.setdefault(uid,v["gold"])==v["gold"]
    assert len(refs)==19
    diag={a["id"]:a for a in csv.DictReader(states.open(encoding="utf-8-sig"))}
    reg={a["id"]:a for a in csv.DictReader(io.StringIO(z.read("per_id.csv").decode()))}
    assert len(reg)==440
    allrows=[]
    cases=[]
    observed={}
    for a in jobs:
        u=a["id"]
        d=diag[u]
        assert all(str(a[k])==d[k] for k in ("uid","mode","role","eq","target_digit","written_digit"))
        probe=reg[u+"_probe"]
        assert all(probe[k]=="True" for k in ["exact","exact_probs","digit"])
        start=a["result"]
        pos=start+a["j"]
        b=len(a["prefix_ids"])
        assert pos==b+a["index"]
        x=dict(id=u,uid=a["uid"],bench=a["bench"],role=a["role"],mode=a["mode"],
               state=d["state"],kind=d["kind"],eq=a["eq"],original=a["val"],target=a["correct"],
               initially_hidden=d["n_hidden"],bf_correct=int(d["bf_correct"]),bf_defer=int(d["bf_defer"]),
               replay_digit=int(d["q_visible_correct"]),gold=refs[a["uid"]])
        tokens={}
        for arm in "ABCD":
            key=u+"_"+arm
            path="results/"+key+"/"
            h=json.loads(z.read(path+"DONE"))
            mr=z.read(path+"meta.json")
            raw=z.read(path+"result.json")
            assert sha(raw)==h["result.json"] and sha(mr)==h["meta.json"]
            m=json.loads(mr)
            assert m["uid"]==a["uid"] and m["id"]==key and m["mode"]==a["mode"]
            r=json.loads(raw)
            seq=tokens[arm]=r["token_ids"]
            assert len(seq)==r["length"] and seq[:b]==a["prefix_ids"]
            assert r["eos"] or len(seq)==24576
            assert r["change"]["written"]==seq[pos]==int(reg[key]["written"])
            if arm!="B": assert seq[pos]==15+a["target_digit" if arm=="C" else "written_digit"]
            if arm in "BD":
                assert r["change"]["step"]>0
                assert r["change"]["operand_ids"]==[seq[b+j] for j in a["operands"]]
            answer=boxed(r["text"])
            assert r["eos"]==bool(answer)
            hit=int(bool(answer) and norm(answer)==norm(x["gold"]))
            if reg[key]["aime_preliminary"]: assert hit==int(reg[key]["aime_preliminary"])
            same_expr=seq[a["start"]:start]==tokens["A"][a["start"]:start]
            good=seq[start:start+a["width"]]==[15+int(t) for t in str(a["correct"])]
            digit=int(seq[pos]==15+a["target_digit"])
            x[arm]=hit
            x[arm+"_eos"]=int(r["eos"])
            x[arm+"_digit"]=digit
            x[arm+"_number"]=int(good and same_expr)
            x[arm+"_box"]=answer
            allrows.append(dict(id=key,uid=a["uid"],role=a["role"],mode=a["mode"],arm=arm,
                alias=m.get("alias",""),eos=int(r["eos"]),length=len(seq),box=answer,gold=x["gold"],
                hit=hit,step=r["change"]["step"],written_id=seq[pos],digit=digit,
                same_expr=int(same_expr),target_number=int(good),sha256=h["result.json"]))
        for contrast in ["AB","AC","AD","DB","BC","DC"]:
            i,j=contrast
            x[contrast+"_same"]=int(tokens[i]==tokens[j])
            x[contrast+"_delta"]=x[j]-x[i]
        assert x["A_digit"]==int(x["role"]=="C") and x["C_digit"]==1
        signature=tuple(tuple(seq) for seq in tokens.values())
        assert observed.setdefault((x["mode"],x["state"]),signature)==signature
        cases.append(x)

assert len(allrows)==352 and sum(bool(r["alias"]) for r in allrows)==124
table("branches.csv",allrows)
table("states.csv",cases)
tests=[]
taskrows=[]
for role in ["E","C","all"]:
    for mode in ["all","Q","K"]:
        group=[x for x in cases if (role=="all" or x["role"]==role) and (mode=="all" or x["mode"]==mode)]
        for scope in ["slots","unique","unique_without_2050","unique_without_demo","unique_completed_AB","unique_AIME"]:
            sub=group if scope=="slots" else list({(x["mode"],x["state"]):x for x in group}.values())
            if scope=="unique_without_2050":sub=[x for x in sub if x["uid"]!="aime/2050"]
            if scope=="unique_without_demo":sub=[x for x in sub if x["uid"]!="aime/2045"]
            if scope=="unique_completed_AB":sub=[x for x in sub if x["A_eos"] and x["B_eos"]]
            if scope=="unique_AIME":sub=[x for x in sub if x["bench"]=="aime"]
            if not sub:continue
            for contrast in ["AB","AC","AD","DB","BC","DC"]:
                i,j=contrast
                diff=[x[j]-x[i] for x in sub]
                by_task=collections.defaultdict(list)
                for x,v in zip(sub,diff):by_task[x["uid"]].append(v)
                means=[Fraction(sum(v),len(v)) for v in by_task.values()]
                if scope=="unique" and mode=="all" and role=="E":
                    for task,v in sorted(by_task.items()):
                        taskrows.append(dict(uid=task,contrast=contrast,n=len(v),wins=v.count(1),losses=v.count(-1),delta=statistics.mean(v)))
                tests.append(dict(role=role,mode=mode,scope=scope,contrast=contrast,n=len(diff),tasks=len(means),
                    first=sum(x[i] for x in sub),second=sum(x[j] for x in sub),wins=diff.count(1),losses=diff.count(-1),
                    same_sequence=sum(x[contrast+"_same"] for x in sub),task_pp=100*float(statistics.mean(means)),
                    tasks_up=sum(v>0 for v in means),tasks_down=sum(v<0 for v in means),p_signflip=exact(means),
                    B_digit=sum(x["B_digit"] for x in sub),B_number=sum(x["B_number"] for x in sub)))
table("contrasts.csv",tests)
table("by_task.csv",taskrows)
mechanism=[]
for scope, sample in [("slots",cases),("unique",list({(x["mode"],x["state"]):x for x in cases}.values()))]:
    for mode in ("all","Q","K"):
        for role in ("E","C"):
            group=[x for x in sample if x["role"]==role and mode in ("all",x["mode"])]
            fixed=[x for x in group if x["B_digit"]]
            flips=[x for x in group if x["AB_delta"]]
            mechanism.append(dict(scope=scope,mode=mode,role=role,n=len(group),
                bf_now_correct=sum(x["bf_correct"] for x in group),
                bf_wrong_B_correct=sum(1-x["bf_correct"] for x in fixed),
                B_digit=len(fixed),B_number=sum(x["B_number"] for x in group),
                B_digit_and_same_BC=sum(x["BC_same"] for x in fixed),
                same_AD=sum(x["AD_same"] for x in group),
                same_AB=sum(x["AB_same"] for x in group),
                AB_final_flips=len(flips),
                flips_with_AD_and_BC_identical=sum(x["AD_same"]*x["BC_same"] for x in flips),
                wins_from_cap=sum(1-x["A_eos"] for x in flips if x["AB_delta"]>0),
                losses_to_cap=sum(1-x["B_eos"] for x in flips if x["AB_delta"]<0)))
table("mechanism.csv",mechanism)
(OUT/"sources.json").write_text(json.dumps(provenance,indent=2)+"\n")
for row in tests:
    if row["role"]=="E" and row["mode"]=="all" and row["scope"]=="unique" or row["role"]=="E" and row["contrast"]=="AB":
        print(*(row[k] for k in ("mode","scope","contrast","n","tasks","first","second","wins","losses","same_sequence","tasks_up","tasks_down","task_pp","p_signflip","B_digit","B_number")))

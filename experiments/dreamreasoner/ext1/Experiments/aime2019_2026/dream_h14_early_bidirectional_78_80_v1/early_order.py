import sys,json,gzip,csv,hashlib,importlib,os,zipfile
from pathlib import Path
from types import SimpleNamespace
from itertools import zip_longest

D,A,R,B=map(Path,sys.argv[1:5])
action=sys.argv[5]
rankcode=(R/"rank.py").read_text()
assert rankcode.count('if sys.argv[3]=="check":')==1

env={"__file__":str(D/"early_order.py"),"__name__":"h14_base"}
prefix=rankcode.split('if sys.argv[3]=="check":')[0]
exec(compile(prefix,"h14_base.py","exec"),env)

p=env["p"]
torch=env["torch"]
tok=env["tok"]
conf=env["conf"]
policy=env["policy"]
inputs=env["inputs"]
rank_positions=env["rank_positions"]
save=env["save"]
modes=env["modes"]

src=(R/"replay90.py").read_text()
assert src.count("        def check_bf():")==1
assert src.count("    select=gen.")==1

left=src.index("        def check_bf():")
right=src.index("    select=gen.",left)

src=src[:left]+'''        if branch["rev"]:
            latest=lambda:decision(
                diagnostic,result.logits,block,mask,step)
            return native(
                block,**dict(kw,past_key_values=mirror))
        latest=lambda:decision(
            diagnostic,
            native(block,**dict(
                kw,past_key_values=mirror)).logits,
            block,mask,step)
        return result

'''+src[right:]

left=src.index('    if branch["name"]=="control":')
right=src.index('    after=item[',left)

src=src[:left]+'''    if not intervened:
        assert tokens==expected, "Unchanged trajectory mismatch"
    assert all(
        branch["tokens_by_pos"].get(i)==t
        for i,t in enumerate(tokens)
    ), "Committed token mismatch"
    branch["tokens"]=tokens
'''+src[right:]

(D/"replay_h14.py").write_text(src)

def record(take,args,check,start,step,n,run):
    masked,ids,prob=args[1:4]
    native=p.ids_where(take)
    hidden=p.ids_where(masked)
    assert native and set(native)<=set(hidden)

    if run["first_start"] is None:
        run["first_start"]=start
    delta=start-run["first_start"]
    assert delta>=0 and delta%32==0
    block=delta//32+1
    active=block<=run["window"]

    chosen=native
    other=None
    other_ids=None
    other_prob=None
    tie=False
    clean=None

    if active:
        ot,op,osel=check()
        other=p.ids_where(osel)
        assert other and set(other)<=set(hidden)
        chosen,tie=rank_positions(
            native,hidden,op[0].tolist())
        assert len(chosen)==len(native)
        assert set(chosen)<=set(hidden)
        other_ids=ot[0,hidden].tolist()
        other_prob=op[0,hidden].tolist()
        run["calls"]+=1
        run["ties"]+=int(tie)

        if chosen!=native:
            diff=set(chosen)^set(native)
            clean=all(
                int(ids[0,j])==int(ot[0,j])
                for j in diff)
            run["changed"]+=1
            run["clean"]+=int(clean)
            run["swaps"]+=len(set(chosen)-set(native))

            event=dict(
                block=block,start=start-n,
                step=step+1,tie=bool(tie),
                same_candidates=clean,
                deferred=[start-n+j for j in
                          sorted(set(native)-set(chosen))],
                promoted=[start-n+j for j in
                          sorted(set(chosen)-set(native))],
                candidates=[
                    dict(
                        position=start-n+j,
                        native_token=int(ids[0,j]),
                        donor_token=int(ot[0,j]),
                        native_text=tok.decode([int(ids[0,j])]),
                        donor_text=tok.decode([int(ot[0,j])]),
                        native_p=float(prob[0,j]),
                        donor_p=float(op[0,j]))
                    for j in sorted(diff)])
            run["events"].append(event)

    for j in chosen:
        pos=start-n+j
        assert pos>=0 and pos not in run["tokens_by_pos"]
        run["tokens_by_pos"][pos]=int(ids[0,j])

    run["trace"].write(json.dumps(
        [start-n,step+1,native,other,chosen,hidden,
         ids[0,hidden].tolist(),prob[0,hidden].tolist(),
         other_ids,other_prob,block,active,bool(tie)],
        separators=(",",":"))+"\n")

    if chosen==native:
        return take
    outmask=torch.zeros_like(take)
    outmask[0,chosen]=True
    return outmask

scope=dict(vars(p),record=record,SimpleNamespace=SimpleNamespace)
exec(compile(src,"replay_h14.py","exec"),scope)

arms=[
    ("q_control",False,0),
    ("bf_control",True,0),
    ("q_bf1",False,1),
    ("bf_q1",True,1),
    ("q_bf4",False,4),
    ("bf_q4",True,4)
]

sig=hashlib.sha256(
    Path(__file__).read_bytes()+src.encode()+
    rankcode.encode()+Path(p.__file__).read_bytes()+
    env["cal"].encode()+env["policy_sha"].encode()
).hexdigest()

def prepare(i,m,rev):
    c,item,prompt,path=inputs(i,m)
    item=dict(item)
    qref=R/f"{i}_{m}_control.json"
    bref=B/f"{i}_bf16_control.json"
    q=p.read(qref)
    b=p.read(bref)

    assert q["token_ids"]==item["token_ids"]
    assert b["prompt_sha256"]==p.digest(prompt.encode())
    assert int(q["correct"])==1
    assert int(b["correct"])==0

    ref=b if rev else q
    item["token_ids"]=ref["token_ids"]
    reference=bref if rev else qref
    return c,item,prompt,ref,reference

def first_diff(a,b):
    return next(
        (j for j,(x,y) in enumerate(zip_longest(a,b))
         if x!=y),None)

def signature(i,m,name,ref):
    return hashlib.sha256(
        (sig+str(i)+m+name).encode()+
        ref.read_bytes()).hexdigest()

jobs=[]
for i in [78,80]:
    for m in modes:
        for name,rev,window in arms:
            c,item,prompt,ref,path=prepare(i,m,rev)
            dest=D/f"{i}_{m}_{name}.json"
            key=signature(i,m,name,path)
            if dest.exists():
                old=p.read(dest)
                assert old["key"]==key
                tr=dest.with_suffix(".jsonl.gz")
                assert tr.is_file()
                assert p.digest(tr.read_bytes())==old["trace_sha256"]
            jobs.append((i,m,name,rev,window))

print("H14 CPU OK | 2 IDs x 2 methods x 6 arms")
print("B32 threshold=.9 greedy cap=16384")
print("Windows 1 and 4 | native token IDs and count")
print("Already saved",
      sum((D/f"{i}_{m}_{a}.json").exists()
          for i,m,a,_,_ in jobs),"/",len(jobs))

if action=="check":
    sys.exit(0)

assert torch.cuda.device_count()==1
print("GPU",torch.cuda.get_device_name(0))

model=p.AutoModelForCausalLM.from_pretrained(
    p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()

gen=importlib.import_module(
    type(model).__module__.rsplit(".",1)[0]+
    ".generation_utils")

qm,params,sha=p.load_qumix()
assert sha==env["cal"]
assert not getattr(model.config,"use_sliding_window",False)

def report(rows):
    tmp=D/"per_id.tmp"
    with tmp.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(D/"per_id.csv")

    lines=[f"Verified {len(rows)}/24"]
    for i in [78,80]:
        for m in modes:
            g=[r for r in rows if r["id"]==i and r["mode"]==m]
            if not g:
                continue
            lines.append(f"\nID {i} | {m}")
            for r in g:
                lines.append(
                    f"{r['arm']:12s} answer={r['pred']} "
                    f"correct={r['correct']} "
                    f"length={r['length']} "
                    f"changed={r['changed']} "
                    f"clean={r['clean']} "
                    f"first_diff={r['first_diff']}")
    tmp=D/"summary.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(D/"summary.txt")

rows=[]
for i,m,name,rev,window in jobs:
    c,item,prompt,ref,path=prepare(i,m,rev)
    dest=D/f"{i}_{m}_{name}.json"
    trace=dest.with_suffix(".jsonl.gz")
    key=signature(i,m,name,path)

    if not dest.exists():
        print("Starting",i,m,name,flush=True)
        tmp=trace.with_suffix(".part")
        run=dict(
            name=name,rev=rev,window=window,
            start=-1,step=-1,first_start=None,
            tokens_by_pos={},events=[],
            calls=0,ties=0,changed=0,clean=0,swaps=0)

        with gzip.open(tmp,"wt",compresslevel=2) as f:
            run["trace"]=f
            _,_,r=scope["replay"](
                model,tok,gen,c,policy["policy"],
                qm,params,(item,prompt),branch=run)

        ts=run["tokens"]
        if window==0:
            assert ts==ref["token_ids"],(i,m,name,"control mismatch")
            assert int(r["nfe"])==int(ref["nfe"])
            assert int(r["correct"])==int(ref["correct"])
        else:
            assert run["calls"]>0
            assert all(e["block"]<=window for e in run["events"])

        tmp.replace(trace)
        r.update(
            id=i,mode=m,arm=name,key=key,
            window=window,reverse=rev,
            source=str(path),gold=c["gold"],
            token_ids=ts,text=tok.decode(ts,skip_special_tokens=True),
            first_diff=first_diff(ts,ref["token_ids"]),
            events=run["events"],
            trace_file=str(trace),
            trace_sha256=p.digest(trace.read_bytes()),
            stats={k:run[k] for k in
                   ("calls","ties","changed","clean","swaps")})
        save(dest,r)

    r=p.read(dest)
    assert r["key"]==key
    row=dict(
        id=i,mode=m,arm=name,window=window,
        pred=r["pred"],correct=int(r["correct"]),
        length=r["length"],nfe=r["nfe"],
        first_diff=r["first_diff"],
        **r["stats"],file=str(dest),
        trace_file=str(trace))
    rows.append(row)
    report(rows)
    print("Verified",len(rows),"/24",i,m,name,
          "answer",r["pred"],"correct",r["correct"],
          "changed",r["stats"]["changed"],
          "first_diff",r["first_diff"],flush=True)

assert len(rows)==24
archive=D/"h14.zip"
tmp=D/"h14.zip.part"
with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
    for row in rows:
        for key in ["file","trace_file"]:
            f=Path(row[key])
            z.write(f,f.name)
    for name in ["early_order.py","replay_h14.py",
                 "per_id.csv","summary.txt"]:
        z.write(D/name,name)
    z.write(R/"rank.py","original_rank.py")
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
tmp.replace(archive)
(D/"FINISHED").write_text("24/24\n")
print((D/"summary.txt").read_text())
print("COMPLETE",archive)

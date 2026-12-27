import sys,json,hashlib,inspect,importlib,gzip,csv,math
from pathlib import Path
from types import SimpleNamespace
def rank_positions(q,hidden,conf):
    # BF ties: retain native K4/V4 selections, then prefer lower index.
    assert 0<len(q)<=len(hidden) and all(math.isfinite(conf[j]) for j in hidden)
    order=sorted(hidden,key=lambda j:(-conf[j],j not in q,j))
    k=len(q)
    return sorted(order[:k]), k<len(order) and conf[order[k-1]]==conf[order[k]]
if sys.argv[1]=="demo":
    for q,h,c in [([0,2],[0,1,2],[.95,.93,.88]),([2],[0,1,2],[.89,.8,.2]),
                  ([2],[0,1,2],[.7,.3,.7]),([1,2],[1,2],[1.,.4,.3])]:
        chosen,tie=rank_positions(q,h,c)
        print("Q",q,"BF-rank",chosen,"tie",tie,"Q tokens",["abc"[j] for j in chosen])
    sys.exit()
out, att = map(Path, sys.argv[1:3])
sys.path.insert(0,str(att))
import probe as p
import torch

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)

import csv, math, hashlib
from types import SimpleNamespace



def gate(run,top,k,hidden):
    if run["name"] in ("early","late"):
        run["eligible"]+=1
        return (hidden>=24)==(run["name"]=="early")
    if top>=.9 or k!=1 or hidden<2:return False
    run["eligible"]+=1
    if run["name"]=="combo":return hidden>=24 and top<=.60
    assert run["name"]=="random"
    return run["eligible"] in run["schedule"]

def record(take,args,check,start,step,n,run):
    masked,ids,prob=args[1:4]
    q=p.ids_where(take)
    hidden=p.ids_where(masked)
    assert q and set(q)<=set(hidden)
    if not gate(run,float(prob[0,hidden].max().item()),len(q),len(hidden)):
        chosen=q
        run["trace"].write(json.dumps([start-n,step+1,q,None,q,hidden,ids[0,hidden].tolist(),prob[0,hidden].tolist(),None,None])+"\n")
    else:
        bt,bp,bs=check()
        b=p.ids_where(bs)
        assert b and set(b)<=set(hidden)
        chosen,tie=rank_positions(q,hidden,bp[0].tolist())
        assert len(chosen)==len(q) and set(chosen)<=set(hidden)
        run["boundary_ties"]+=int(tie)
        run["different"]+=int(q!=b)
        run["count_change"]+=int(len(q)!=len(b))  # hypothetical BF-full only
        run["clean"]+=int(chosen!=q and all(int(ids[0,j])==int(bt[0,j]) for j in set(q)^set(chosen)))
        run["changed"]+=int(chosen!=q)
        run["distinct"]+=int(chosen!=b)
        run["bf_calls"]+=1
        run["trace"].write(json.dumps([start-n,step+1,q,b,chosen,hidden,ids[0,hidden].tolist(),
             prob[0,hidden].tolist(),bt[0,hidden].tolist(),bp[0,hidden].tolist()],separators=(",",":"))+"\n")
    for j in chosen:
        pos=start-n+j
        assert pos>=0 and pos not in run["tokens_by_pos"]
        run["tokens_by_pos"][pos]=int(ids[0,j])
    if chosen==q:return take
    outmask=torch.zeros_like(take)
    outmask[0,chosen]=True
    return outmask

source = inspect.getsource(p.replay)
def replace_section(a,b,new):
    global source
    assert source.count(a)==1 and source.count(b)==1, (a,b)
    left = source.index(a)
    right = source.index(b,left)
    source = source[:left]+new+source[right:]

replace_section("        positions=[p for p in range","    select=gen._select_transfer_index",
"""        def check_bf():
            bf=native(block,**dict(kw,past_key_values=mirror)).logits
            return decision(diagnostic,bf,block,mask,step)
        latest=check_bf
        return result

""")
replace_section("        if latest is not None","    model.forward=observe",
"""        take=record(take,args,latest,active_start,step,n,branch)
        intervened=branch["changed"]>0
        return take
    generator=gen
    diagnostic=SimpleNamespace(**vars(gen))
""")
replace_section("    if branch is None:\n        assert int(res.nfe)", "    after=item[",
"""    if branch["name"]=="control":
        assert tokens==expected, "Control differs from archived token sequence"
        assert int(res.nfe)==item["qumix_nfe" if is_qm else "nfe"]
    else:
        if not intervened: assert tokens==expected
    assert all(branch["tokens_by_pos"].get(i)==t for i,t in enumerate(tokens)), "Committed token mismatch"
    branch["tokens"]=tokens
""")
scope=dict(vars(p),record=record,SimpleNamespace=SimpleNamespace)
exec(compile(source,"replay90.py","exec"),scope)
(out/"replay90.py").write_text(source)
modes=["qumix_k4v4","dllm_kvq_k4v4"]
ids=[*range(60,90),*range(2005,2065)]
policy_path=p.KV/"policy.json"
policy=p.read(policy_path)
cal=p.digest((p.QM/"calibration_k4v4.pt").read_bytes())
policy_sha=p.digest(policy_path.read_bytes())
assert policy["v_bits"]==4
def inputs(i,mode):
    qpath=p.QM/f"qumix_{i}.json"
    kpath=p.KV/f"kvq_{i}.json"
    q,k=p.read(qpath),p.read(kpath)
    prompt=k["meta"]["prompt"]
    assert q["id"]==i and q["calibration_sha256"]==cal
    assert q["prompt_sha256"]==p.digest(prompt.encode())
    assert k["meta"]["policy_hash"]==policy_sha
    assert q["block"]==32 and q["threshold"]==.9
    item,path=(q,qpath) if mode==modes[0] else (k,kpath)
    c=dict(id=i,mode=mode,gold=q["accepted_answers"],query_offsets=[],bf_correct=int(q["bf16_correct"]))
    return c,item,prompt,path
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
sig=p.digest(Path(__file__).read_bytes()+Path(p.__file__).read_bytes()+source.encode()+cal.encode()+policy_sha.encode())
def key(path,prompt,c):
    return p.digest(path.read_bytes()+prompt.encode()+json.dumps(c,sort_keys=True).encode()+sig.encode())
def baseline(item,mode,c):
    text=tok.decode(item["token_ids"],skip_special_tokens=True)
    after=item["after_think"] if mode==modes[0] else item["meta"]["after_think"]
    pred=p.answer(text,after)
    return dict(pred=pred,correct=int(pred in c["gold"]),length=len(item["token_ids"]),nfe=item["qumix_nfe" if mode==modes[0] else "nfe"])
import random
archive=Path(sys.argv[4])
ids=[i for i in ids if i!=62]
arms=('control','bf_rank','combo','random','early','late','h9')
stats=('eligible','bf_calls','changed','clean','boundary_ties')
def prior(i,m,name,c,item):
    f=archive/f'{i}_{m}_{name}.json'
    if not f.exists() and name=='bf_rank' and i==2064:return None
    d=p.read(f)
    assert (d['id'],d['mode'],d['name'],d['gold'])==(i,m,name,c['gold'])
    assert d['correct']==(d['pred'] in c['gold']) and len(d['token_ids'])==d['length']
    if name=='control':assert d['token_ids']==item['token_ids'] and all(d[k]==v for k,v in baseline(item,m,c).items())
    return d
def validate(f,signature,name):
    d=p.read(f)
    assert d['key']==signature and d['name']==name and d['correct']==(d['pred'] in d['gold'])
    assert d['trace_sha']==p.digest(Path(d['trace_file']).read_bytes())
    return d
def schedule(i,m,n,budget):
    return set(random.Random('H11v1/'+str(i)+'/'+m).sample(range(1,n+1),budget))
def report(rows):
    tmp=out/'per_id.tmp'
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(out/'per_id.csv')
    lines=[f'Verified {len(rows)}/178 | no pilot 62']
    for m in modes:
        g=[r for r in rows if r['mode']==m]
        if not g:continue
        lines.append(f'{m} n={len(g)} balanced={sum(r["balanced"] for r in g)}')
        for a in arms:
            z=[r for r in g if r[a+'_correct'] is not None]
            lines.append(f'{a}: correct {sum(r[a+"_correct"] for r in z)}/{len(z)} BF calls {sum(r[a+"_bf_calls"] for r in z)} changed {sum(r[a+"_changed"] for r in z)}')
        for a,b in [('early','late'),('early','control'),('late','control'),('combo','control'),('combo','random'),('combo','h9'),('combo','bf_rank')]:
            z=[r for r in g if r[b+'_correct'] is not None]
            w=[r['id'] for r in z if r[a+'_correct']>r[b+'_correct']]
            l=[r['id'] for r in z if r[a+'_correct']<r[b+'_correct']]
            lines.append(f'{a} vs {b} n={len(z)} wins={w} losses={l}')
    tmp=out/'summary.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out/'summary.txt')
checking=sys.argv[3]=='check'
if not checking:
    assert sys.argv[3]=='run'
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and torch.cuda.device_count()==1
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,sha=p.load_qumix()
    assert sha==cal and not getattr(model.config,'use_sliding_window',False)
rows=[]
done=0
for i in ids:
    for m in modes:
        c,item,prompt,path=inputs(i,m)
        signature=key(path,prompt,c)
        row=dict(id=i,mode=m,bf_correct=c['bf_correct'],gold=c['gold'],source=str(path))
        for name in arms:
            filename=f'{i}_{m}_{name}.json'
            if name=="h9":
                dest=out.parent/"dream_h9_selective060_v1"/f"{i}_{m}_selective.json"
                d=None
                if dest.exists():
                    try:
                        h=p.read(dest)
                        assert (h["id"],h["mode"],h["name"],h["gold"])==(i,m,"selective",c["gold"])
                        assert h["correct"]==(h["pred"] in c["gold"])
                        assert all(k in h for k in ("pred","length","nfe","trace_file"))
                        assert all(isinstance(h["stats"][k],int) for k in ("bf_calls","changed"))
                        d=h
                    except Exception as exc:
                        print("Skipping H9 reference",dest,repr(exc),flush=True)
            elif name in arms[:2]:
                dest=archive/filename
                d=prior(i,m,name,c,item)
            else:
                dest=out/filename
                if not dest.exists():
                    if checking:continue
                    run=dict(name=name,start=-1,step=-1,tokens_by_pos={},eligible=0,boundary_ties=0,different=0,count_change=0,clean=0,changed=0,distinct=0,bf_calls=0,schedule=set())
                    if name=='random':
                        run['schedule']=schedule(i,m,row['combo_eligible'],row['combo_bf_calls'])
                    trace=dest.with_suffix('.jsonl.gz')
                    tmp=trace.with_suffix('.part')
                    print('Starting',i,m,name,flush=True)
                    with gzip.open(tmp,'wt',compresslevel=2) as stream:
                        run['trace']=stream
                        _,_,result=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
                    if name=='random':assert run['bf_calls']<=row['combo_bf_calls']
                    tmp.replace(trace)
                    result.update(id=i,mode=m,name=name,key=signature,source=str(path),token_ids=run['tokens'],text=tok.decode(run['tokens'],skip_special_tokens=True),gold=c['gold'],trace_file=str(trace),trace_sha=p.digest(trace.read_bytes()),schedule=sorted(run['schedule']),stats={k:run[k] for k in stats})
                    save(dest,result)
                    print('Saved',dest.name,result['pred'],run['bf_calls'],flush=True)
                d=validate(dest,signature,name)
                done+=1
            row[name+'_file']=str(dest) if d else ''
            for k in ('correct','pred','length','nfe','trace_file'):
                row[name+'_'+k]=d[k] if d else None
            for k in stats:row[name+'_'+k]=d['stats'].get(k) if d else None
        else:
            if checking:continue
            row['balanced']=int(row['combo_bf_calls']==row['random_bf_calls'])
            rows.append(row)
            if not checking:
                report(rows)
                print('Verified',len(rows),'/178',i,m,flush=True)
if checking:
    print('H11 CPU OK | 89 x 2 | native b32 threshold .9 cap 16384 | saved',done,'/712')
else:
    assert len(rows)==178
    (out/'FINISHED').write_text('178/178\n')

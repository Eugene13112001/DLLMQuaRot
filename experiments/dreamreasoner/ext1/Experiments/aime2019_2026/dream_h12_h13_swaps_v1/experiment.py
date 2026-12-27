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
    if top>=.9 or k!=1 or hidden<2:return False
    run["eligible"]+=1
    arm,budget,seed=run["name"].split("_")
    if run["changed"]>=int(budget):return False
    if arm=="low" and top>.6:return False
    if arm=="medium" and top<=.6:return False
    assert arm in ("low","medium","random")
    run["available"]+=1
    # Shared random gate, independent of outputs or archived lengths.
    key=f'h1213v1/{seed}/{run["case"]}/{run["eligible"]}'
    return hashlib.sha256(key.encode()).digest()[0]<128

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

arms=['control']+[f'{a}_{b}_{seed}' for seed in range(2) for b in (1,4) for a in ('low','medium','random')]
stats=('eligible','available','bf_calls','changed','clean','boundary_ties')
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
def report(rows):
    tmp=out/'per_id.tmp'
    with tmp.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(out/'per_id.csv')
    lines=[f'Saved {len(rows)}/2136 | 89 IDs x 2 methods x 2 seeds x 2 caps x 3 policies']
    for m in modes:
        for seed in range(2):
            sub=[r for r in rows if r['mode']==m and r['seed']==seed]
            by={(r['id'],r['arm'],r['budget']):r for r in sub}
            complete=[i for i in ids if all((i,a,b) in by for a in ('low','medium','random') for b in (1,4))]
            if not complete: continue
            lines.append(f'{m} seed={seed} complete={len(complete)}')
            for b in (1,4):
                exact=[i for i in complete if all(by[i,a,b]['changed']==b for a in ('low','medium','random'))]
                for a in ('low','medium','random'):
                    g=[by[i,a,b] for i in complete]
                    w=sum(x['correct']>x['control'] for x in g)
                    l=sum(x['correct']<x['control'] for x in g)
                    lines.append(f"{a} cap={b} correct={sum(x['correct'] for x in g)} fixed={w} spoiled={l} exact3={sum(by[i,a,b]['correct'] for i in exact)}/{len(exact)} BFcalls={sum(x['bf_calls'] for x in g)} swaps={sum(x['changed'] for x in g)}")
    tmp=out/'summary.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out/'summary.txt')
checking=sys.argv[3]=='check'
if not checking:
    assert sys.argv[3]=='run'
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,sha=p.load_qumix()
    assert sha==cal and not getattr(model.config,'use_sliding_window',False)
rows=[]
for seed in range(2):
  for i in ids:
    for m in modes:
        c,item,prompt,path=inputs(i,m)
        signature=key(path,prompt,c)
        control=prior(i,m,'control',c,item)
        for name in arms[1+6*seed:7+6*seed]:
            a,b,s=name.split('_')
            assert int(s)==seed
            dest=out/f'{i}_{m}_{name}.json'
            if not dest.exists():
                if checking:continue
                run=dict(name=name,case=f'{i}/{m}',start=-1,step=-1,tokens_by_pos={},eligible=0,available=0,boundary_ties=0,different=0,count_change=0,clean=0,changed=0,distinct=0,bf_calls=0)
                trace=dest.with_suffix('.jsonl.gz')
                tmp=trace.with_suffix('.part')
                print('Starting',i,m,name,flush=True)
                with gzip.open(tmp,'wt',compresslevel=2) as stream:
                    run['trace']=stream
                    _,_,result=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
                tmp.replace(trace)
                result.update(id=i,mode=m,name=name,key=signature,source=str(path),token_ids=run['tokens'],text=tok.decode(run['tokens'],skip_special_tokens=True),gold=c['gold'],trace_file=str(trace),trace_sha=p.digest(trace.read_bytes()),stats={k:run[k] for k in stats})
                save(dest,result)
            d=validate(dest,signature,name)
            assert d['stats']['changed']<=int(b) and d['id']==i and d['mode']==m
            rows.append(dict(id=i,mode=m,seed=seed,arm=a,budget=int(b),control=int(control['correct']),control_pred=control['pred'],bf_correct=c['bf_correct'],correct=int(d['correct']),pred=d['pred'],length=d['length'],nfe=d['nfe'],file=str(dest),control_file=str(archive/f'{i}_{m}_control.json'),trace=d['trace_file'],**d['stats']))
            if not checking:
                report(rows)
                print('Verified',len(rows),'/2136',i,m,name,d['stats'],flush=True)
if checking:
    print('CPU OK | saved',len(rows),'/2136')
else:
    assert len(rows)==2136
    (out/'FINISHED').write_text('2136/2136\n')

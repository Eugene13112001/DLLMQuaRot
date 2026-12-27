import ast,csv,gzip,hashlib,importlib,json,math,os,shutil,sys,time,zipfile
from pathlib import Path
from types import SimpleNamespace
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):
    t=f.with_suffix(f.suffix+'.tmp')
    t.write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
    t.replace(f)
def decisions(f):
    with gzip.open(f,'rt') as stream:
        for line in stream:
            b,s,q,bf,ch,h,t,pr,bt,bp=json.loads(line)
            if b>=16384:break
            yield b,s,q,bf,ch
def checkprefix(old,new,t,u):
    assert old==new[:16384] and len(old)==16384 and len(new)<=24576,u
    it=decisions(u)
    count=0
    for count,x in enumerate(decisions(t),1):
        assert next(it,None)==x,(u,count,'selection mismatch')
    assert count>0
    return count
def extract(f,names):
    z=ast.parse(f.read_text(encoding='utf8'))
    nodes=[x for x in z.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert len(nodes)==len(names),f
    env=dict(globals())
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(f),'exec'),env)
    return env
def patch(src):
    for x,y in [('max_new_tokens=16384','max_new_tokens=24576'),('if not intervened: assert tokens==expected','if not intervened: assert tokens[:16384]==expected[:16384]')]:
        assert src.count(x)==1,x
        src=src.replace(x,y)
    compile(src,'replay24.py','exec')
    return src
if sys.argv[1]=='offline':
    R,L=map(Path,sys.argv[2:4])
    patch((R/'replay90.py').read_text())
    extract(R/'rank.py',{'record','rank_positions'})
    extract(L/'experiment.py',{'record','gate','rank_positions','inputs'})
    n=k=passes=0
    for f in R.glob('*_bf_rank.json'):
        d=json.loads(f.read_bytes())
        if d['id']==62:continue
        n+=1
        if d['length']==16384:
            t=f.with_suffix('.jsonl.gz')
            passes+=checkprefix(d['token_ids'],d['token_ids'],t,t)
            k+=1
    print('Local BF-rank:',n,'capped',k,'trace steps',passes)
    sys.exit()
O,A,R=map(Path,sys.argv[1:4])
L=O.parent/'dream_h12_h13_swaps_v1'
sys.path.insert(0,str(A))
import probe as p
import torch
modes=['qumix_k4v4','dllm_kvq_k4v4']
arms=['low_4_0','bf_rank']
policy=p.read(p.KV/'policy.json')
policy_sha=sha(p.KV/'policy.json')
cal=sha(p.QM/'calibration_k4v4.pt')
assert policy['v_bits']==4
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
src=patch((R/'replay90.py').read_text())
(O/'replay24.py').write_text(src)
codes=[L/'experiment.py',R/'rank.py',R/'replay90.py',Path(p.__file__),Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py',p.KV/'policy.json',Path(__file__)]
sig=p.digest((cal+''.join(sha(x) for x in codes)).encode())
for j,f in enumerate(codes[:-1]):shutil.copyfile(f,O/f'source_{j}_{f.name}')
low=extract(codes[0],{'record','rank_positions','gate','inputs'})
rank=extract(codes[1],{'record','rank_positions'})
replays={}
for name,env in zip(arms,[low,rank]):
    scope=dict(vars(p),record=env['record'],SimpleNamespace=SimpleNamespace)
    exec(compile(src,'replay24.py','exec'),scope)
    replays[name]=scope['replay']
ids=[i for i in [*range(60,90),*range(2005,2065)] if i!=62]
rows=[]; jobs=[]; plan=[]; missing=[]
def report():
    done={Path(x['file']).name for x in rows}
    save(O/'plan.json',dict(capped=plan,missing=missing,pending=[x for x in plan if x not in done],signature=sig))
    if rows:
        t=O/'per_id.tmp'
        with t.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        t.replace(O/'per_id.csv')
    lines=[f'Checked {len(rows)}/356 | pending {len(plan)-sum(x["extended"] for x in rows)} | missing {missing}']
    for m in modes:
        for arm in arms:
            g=[x for x in rows if x['mode']==m and x['name']==arm]
            lines.append(f"{m} {arm} {len(g)}/89 control24={sum(x['control24'] for x in g)} correct={sum(x['correct'] for x in g)} extended={sum(x['extended'] for x in g)} cap24={sum(x['length']==24576 for x in g)} fixed_by_extension={[x['id'] for x in g if x['correct']>x['old_correct']]} lost_by_extension={[x['id'] for x in g if x['correct']<x['old_correct']]}")
    s='\n'.join(lines)+'\n'
    t=O/'summary.tmp';t.write_text(s);t.replace(O/'summary.txt');print(s,flush=True)
def accept(job):
    i,m,name,f,t,dest,tr,key,control=job
    old=p.read(f);d=p.read(dest)
    assert d['key']==key and d['trace_sha']==sha(tr) and d['trace_file']==str(tr),dest
    assert (d['id'],d['mode'],d['name'],d['gold'])==(i,m,name,old['gold'])
    assert d['length']==len(d['token_ids'])<=24576 and d['correct']==(d['pred'] in d['gold'])
    assert d['token_ids'][:16384]==old['token_ids']
    if old['length']==16384:assert d['prefix_steps']>0
    else:assert sha(t)==sha(tr)
    if name==arms[0]:assert d['stats']['changed']<=4
    rows.append(dict(id=i,mode=m,name=name,control24=control,old_correct=int(old['correct']),correct=int(d['correct']),old_pred=old['pred'],pred=d['pred'],old_length=old['length'],length=d['length'],extended=int(old['length']==16384),nfe=d['nfe'],bf_calls=d['stats']['bf_calls'],swaps=d['stats']['changed'],file=str(dest),trace=str(tr),original=str(f),trace_sha=d['trace_sha']))
for i in ids:
    for m in modes:
        c,item,prompt,path=low['inputs'](i,m)
        ctrl=p.read(R/f'{i}_{m}_control.json')
        assert ctrl['token_ids']==item['token_ids']
        # Only control scoring uses the verified Dec 8 extension deltas.
        fixed=i in ({2038,2048,2061} if m==modes[0] else {2024})
        if fixed:assert not ctrl['correct'] and len(ctrl['token_ids'])==16384
        for name,folder in zip(arms,[L,R]):
            f=folder/f'{i}_{m}_{name}.json'
            if not f.exists() and i==2064 and name=='bf_rank':
                missing.append(f.name);continue
            d=p.read(f);t=f.with_suffix('.jsonl.gz')
            assert (d['id'],d['mode'],d['name'],d['gold'])==(i,m,name,c['gold']),f
            assert d['length']==len(d['token_ids'])<=16384 and d['length']>0 and tok.eos_token_id not in d['token_ids'],f
            assert d['correct']==(d['pred'] in d['gold'])
            th=sha(t)
            assert d.get('trace_sha',th)==th,t
            key=p.digest((sig+sha(f)+th+sha(path)+prompt).encode())
            dest=O/f.name;tr=O/t.name
            job=(i,m,name,f,t,dest,tr,key,int(ctrl['correct'] or fixed))
            if d['length']==16384:plan.append(f.name)
            elif not dest.exists():
                tmp=tr.with_suffix('.copy');shutil.copyfile(t,tmp);tmp.replace(tr)
                d.update(original_key=d['key'],key=key,trace_file=str(tr),trace_sha=th,budget=24576,extended=False)
                save(dest,d)
            if dest.exists():accept(job)
            else:jobs.append(job)
save(O/'plan.json',dict(capped=plan,missing=missing,pending=[j[3].name for j in jobs],signature=sig))
print('Selected',len(plan),plan)
report()
if sys.argv[4]=='check':sys.exit()
assert sys.argv[4]=='run'
if jobs:
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,weight_sha=p.load_qumix()
    assert weight_sha==cal and not getattr(model.config,'use_sliding_window',False)
    save(O/f'runtime_{time.time_ns()}.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),uuid=os.getenv('CUDA_VISIBLE_DEVICES'),revision=p.REV,signature=sig,calibration=cal,policy_sha=policy_sha))
for job in jobs:
    i,m,name,f,t,dest,tr,key,control=job
    old=p.read(f)
    assert old['length']==16384 and not dest.exists()
    if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
    print('Starting',dest.name,flush=True)
    c,item,prompt,path=low['inputs'](i,m)
    stats=('eligible','available','boundary_ties','different','count_change','clean','changed','distinct','bf_calls')
    run=dict(name=name,case=f'{i}/{m}',start=-1,step=-1,tokens_by_pos={},**dict.fromkeys(stats,0))
    tmp=tr.with_suffix('.part')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with gzip.open(tmp,'wt',compresslevel=2) as stream:
        run['trace']=stream
        _,_,d=replays[name](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
    torch.cuda.synchronize()
    tokens=run['tokens']
    d.update(id=i,mode=m,name=name,key=key,original_key=old['key'],source=str(path),token_ids=tokens,text=tok.decode(tokens,skip_special_tokens=True),gold=c['gold'],trace_file=str(tr),trace_sha=sha(tmp),stats={k:run[k] for k in stats if name==arms[0] or k not in ('eligible','available')},budget=24576,extended=True,prompt=prompt,seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),uuid=os.getenv('CUDA_VISIBLE_DEVICES'))
    try:
        d['prefix_steps']=checkprefix(old['token_ids'],tokens,t,tmp)
    except AssertionError as e:
        bad=O/f'mismatch_{dest.stem}_{time.time_ns()}.json'
        tmp.replace(bad.with_suffix('.jsonl.gz'));d['trace_file']=str(bad.with_suffix('.jsonl.gz'))
        save(bad,d);print('Rejected',bad,e);continue
    tmp.replace(tr);save(dest,d);accept(job);report()
if len(rows)!=356:raise RuntimeError('Incomplete, see missing inputs or mismatch files')
save(O/'plan.json',dict(capped=plan,missing=[],pending=[],signature=sig))
with zipfile.ZipFile(O/'archive.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in O.iterdir():
        if f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(O/'archive.tmp') as z:assert z.testzip() is None
(O/'archive.tmp').replace(O/'low_rank_24576.zip')
save(O/'FINISHED',dict(verified=len(rows),extended=len(plan),sha256=sha(O/'low_rank_24576.zip')))

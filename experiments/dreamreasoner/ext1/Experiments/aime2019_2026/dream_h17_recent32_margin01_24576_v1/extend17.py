import sys,json,gzip,hashlib,importlib,csv,zipfile
from pathlib import Path
from types import SimpleNamespace
O,A,R=map(Path,sys.argv[1:4])
sys.path.insert(0,str(A))
import probe as p
import torch
src=(R/'replay90.py').read_text()
def change(x,y):
    global src
    assert src.count(x)==1,x
    src=src.replace(x,y)
change('mirror=copy.deepcopy(cache)','mirror=False')
change('            native(block,**dict(kw,past_key_values=mirror))\n','')
change('for chunks in obs.raw: chunks.clear()', '''branch["recent"]=[tuple(v[:,:,-32:].clone() for v in x[-1]) for x in obs.raw]
                for chunks in obs.raw: chunks.clear()''')
change('            quant_cache=None\n','''            if not obs:
                branch["recent"]=[(l.keys[:,:,-32:].clone(),l.values[:,:,-32:].clone()) for l in cache.layers]
            quant_cache=None
''')
change('bf=native(block,**dict(kw,past_key_values=mirror)).logits','bf=probe32(native,block,qkw,branch["recent"])')
assert 'past_key_values=mirror' not in src
original_replay=src
change('max_new_tokens=16384','max_new_tokens=24576')
change('if not intervened: assert tokens==expected','if not intervened: assert (tokens==expected if len(expected)<16384 else tokens[:16384]==expected)')
def probe32(native,block,kw,recent):
    assert not kw['store_kv']
    layers=kw['past_key_values'].layers
    assert len(layers)==len(recent)
    saved=[]
    try:
        for l,pair in zip(layers,recent):
            for dst,v in zip((l.keys,l.values),pair):
                tail=dst[:,:,-32:]
                assert tail.shape==v.shape and v.shape[2]==32
                saved.append((tail,tail.clone()))
                tail.copy_(v)
        return native(block,**kw).logits
    finally:
        for tail,v in saved:tail.copy_(v)
def record(take,args,check,start,step,n,run):
    hidden,ids,prob=args[1:4]
    b=start-n
    q=p.ids_where(take)
    h=p.ids_where(hidden)
    assert q and set(q)<=set(h)
    t=ids[0,h].tolist()
    pr=prob[0,h].tolist()
    ch=q
    row=dict(block=b,step=step+1,hidden=h,tokens=t,probs=pr,q=q)
    run['passes']+=1
    if b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02:
        u,v,_=check()
        pp=v[0,h].tolist()
        assert all(math.isfinite(x) for x in pp)
        j=min(range(len(h)),key=lambda k:(-pp[k],h[k]!=q[0],h[k]))
        margin=pp[j]-max(x for k,x in enumerate(pp) if k!=j)
        run['checks']+=1
        if h[j]!=q[0]:
            run['proposed']+=1
            if margin>=.01:
                ch=[h[j]]
                run['changed']+=1
        row.update(local=h[j],local_tokens=u[0,h].tolist(),local_probs=pp,margin=margin)
    row['chosen']=ch
    run['trace'].write(json.dumps(row,separators=(',',':'))+'\n')
    for k in ch:
        pos=b+k
        assert pos>=0 and pos not in run['tokens_by_pos']
        run['tokens_by_pos'][pos]=t[h.index(k)]
    if q==ch:return take
    z=torch.zeros_like(take)
    z[0,ch]=True
    return z
scope=dict(vars(p),record=record,probe32=probe32,SimpleNamespace=SimpleNamespace)
exec(compile(src,'recent_replay.py','exec'),scope)
(O/'recent_replay.py').write_text(src)
modes=['qumix_k4v4','dllm_kvq_k4v4']
policy=p.read(p.KV/'policy.json')
cal=p.digest((p.QM/'calibration_k4v4.pt').read_bytes())
assert policy['v_bits']==4
H=O.parent/'dream_h17_recent32_margin01_v1'
oldsig=p.digest((p.QM/'quant_runner_k4v4.py').read_bytes()+Path(p.kv.__file__).read_bytes()+(H/'test17.py').read_bytes()+original_replay.encode()+Path(p.__file__).read_bytes()+cal.encode()+(p.KV/'policy.json').read_bytes())
sig=p.digest((p.QM/'quant_runner_k4v4.py').read_bytes()+Path(p.kv.__file__).read_bytes()+Path(__file__).read_bytes()+src.encode()+Path(p.__file__).read_bytes()+cal.encode()+(p.KV/'policy.json').read_bytes())
import time,math,os,shutil
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
def write(f,d):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
    tmp.replace(f)
def cycle(x):
    for k in range(1,min(512,len(x)//3)+1):
        if len(x)>=max(128,3*k) and x[-1]==x[-1-k]:
            L=max(128,3*k)-k
            if x[-L:]==x[-L-k:-k]:return k
    return 0
ids=[i for i in [*range(60,90),*range(2005,2065)] if i not in (60,61,62,2005,2006,2035,2036)]
jobs=[];rows=[]
assert len(ids)==83
for i in ids:
    kf=p.KV/f'kvq_{i}.json'
    qf=p.QM/f'qumix_{i}.json'
    k,q=p.read(kf),p.read(qf)
    prompt=k['meta']['prompt']
    assert q['id']==i and q['block']==32 and q['threshold']==.9
    assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
    assert k['meta']['policy_hash']==p.digest((p.KV/'policy.json').read_bytes())
    for m in modes:
        c=dict(id=i,mode=m,gold=q['accepted_answers'],query_offsets=[])
        item=q if m==modes[0] else k
        f=R/f'{i}_{m}_control.json'
        ctrl=p.read(f)
        assert (ctrl['id'],ctrl['mode'],ctrl['name'])==(i,m,'control')
        assert ctrl['token_ids']==item['token_ids']
        after=item['after_think'] if m==modes[0] else item['meta']['after_think']
        assert ctrl['pred']==p.answer(tok.decode(ctrl['token_ids'],skip_special_tokens=True),after)
        assert ctrl['correct']==(ctrl['pred'] in c['gold'])
        assert ctrl['nfe']==item['qumix_nfe' if m==modes[0] else 'nfe']
        key=p.digest(sig.encode()+qf.read_bytes()+kf.read_bytes()+f.read_bytes())
        dest=O/f'{i}_{m}.json'
        tr=dest.with_suffix('.jsonl.gz')
        base=dict(id=i,mode=m,control=int(ctrl['correct']),bf16=int(q['bf16_correct']),
            control_pred=ctrl['pred'],control_length=len(ctrl['token_ids']),control_nfe=ctrl['nfe'],
            control_cycle=cycle(ctrl['token_ids']),control_file=str(f),file=str(dest),trace=str(tr))
        old=H/dest.name
        ot=H/tr.name
        prev=p.read(old)
        oldkey=p.digest(oldsig.encode()+qf.read_bytes()+kf.read_bytes()+f.read_bytes())
        assert prev['key']==oldkey and prev['trace_sha']==p.digest(ot.read_bytes()),old
        assert all(prev[k]==v for k,v in dict(base,file=str(old),trace=str(ot)).items()),old
        n=len(prev['token_ids'])
        assert n==prev['length'] and 0<n<=16384 and tok.eos_token_id not in prev['token_ids'],old
        assert prev['correct']==(prev['pred'] in c['gold'])
        extra=i in ({2038,2048,2061} if m==modes[0] else {2024})
        if extra:assert not base['control'] and base['control_length']==16384
        for field in ('control','control_pred','control_length','control_nfe','control_cycle','control_file','bf16'):
            base[field+'_16k']=base.pop(field)
        base.update(control=int(base['control_16k'] or extra),bf16=int(base['bf16_16k'] or i in (2016,2032,2057)),
            original_length=n,original_correct=int(prev['correct']),original_pred=prev['pred'],
            original_file=str(old),original_sha=p.digest(old.read_bytes()),extended=int(n==16384),budget=24576)
        key=p.digest((key+base['original_sha']).encode())
        if n<16384 and not dest.exists():
            tmp=tr.with_suffix('.copy')
            shutil.copyfile(ot,tmp)
            tmp.replace(tr)
            prev.update(base,key=key)
            write(dest,prev)
        jobs.append((c,item,prompt,key,dest,tr,base))
plan={m:[j[0]['id'] for j in jobs if j[6]['extended'] and j[6]['mode']==m] for m in modes}
print('Capped H17 only:',plan,flush=True)
write(O/'plan.json',plan)
def verified(job):
    c,item,prompt,key,dest,tr,base=job
    d=p.read(dest)
    assert d['key']==key and d['trace_sha']==p.digest(tr.read_bytes()),dest
    assert d['correct']==(d['pred'] in c['gold']) and len(d['token_ids'])==d['length']
    prior=p.read(Path(base['original_file']))
    assert d['token_ids'][:16384]==prior['token_ids'] and d['length']<=24576,dest
    if not base['extended']:assert d['trace_sha']==prior['trace_sha']
    assert d['changed']<=d['proposed']<=d['checks']<=d['passes']
    assert all(d[k]==v for k,v in base.items())
    return {k:v for k,v in d.items() if k not in ('token_ids','text','gold')}
def report():
    if rows:
        with (O/'per_id.tmp').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
            w.writeheader();w.writerows(rows)
        (O/'per_id.tmp').replace(O/'per_id.csv')
    lines=[f'Checked {len(rows)}/166']
    for m in modes:
        g=[x for x in rows if x['mode']==m]
        def total(k):return sum(x[k] for x in g)
        fixed=[x['id'] for x in g if x['correct']>x['control']]
        lost=[x['id'] for x in g if x['correct']<x['control']]
        lines.append(f"{m} {len(g)}/83 control={total('control')} H17={total('correct')} BF16={total('bf16')} fixed={fixed} spoiled={lost}")
        lines.append(f"extended={total('extended')}/{len(plan[m])} cap24={sum(x['length']==24576 for x in g)} fixed_by_extension={[x['id'] for x in g if x['correct']>x['original_correct']]} lost_by_extension={[x['id'] for x in g if x['correct']<x['original_correct']]}")
    s='\n'.join(lines)+'\n'
    (O/'summary.tmp').write_text(s)
    (O/'summary.tmp').replace(O/'summary.txt')
    print(s,flush=True)
for job in jobs:
    if job[4].exists():rows.append(verified(job))
report()
if sys.argv[4]=='check':
    print('H17 CPU OK | b32 greedy .9 cap24576 | top<=.60 gap<=.02 margin>=.01 | no swap cap')
    sys.exit()
assert sys.argv[4]=='run'
if len(rows)<166:
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,sha=p.load_qumix()
    assert sha==cal and not getattr(model.config,'use_sliding_window',False)
    write(O/f'runtime_{time.time_ns()}.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),uuid=os.getenv('CUDA_VISIBLE_DEVICES'),revision=p.REV,signature=sig,ids=ids))
for job in jobs:
    c,item,prompt,key,dest,tr,base=job
    if dest.exists():continue
    assert base['extended']==1
    print('Starting',dest.name,flush=True)
    if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free. Resume later.')
    run=dict(name='h17',start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={})
    part=tr.with_suffix('.part')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    with gzip.open(part,'wt',compresslevel=2) as stream:
        run['trace']=stream
        _,_,res=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    tokens=run['tokens']
    prior=p.read(Path(base['original_file']))
    if tokens[:16384]!=prior['token_ids'] or len(tokens)>24576:
        bad=O/f'mismatch_{dest.stem}_{time.time_ns()}.json'
        write(bad,dict(token_ids=tokens,original=base['original_file']))
        part.replace(bad.with_suffix('.jsonl.gz'))
        raise RuntimeError(f'H17 prefix mismatch: {bad}')
    with gzip.open(part,'rt') as fp:assert sum(1 for _ in fp)==run['passes']
    part.replace(tr)
    cap=dict(base)
    cap.update(res)
    cap.update(key=key,gold=c['gold'],token_ids=tokens,text=tok.decode(tokens,skip_special_tokens=True),
        cycle=cycle(tokens),seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),
        trace_sha=p.digest(tr.read_bytes()),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        **{k:run[k] for k in ('changed','proposed','checks','passes')})
    write(dest,cap)
    rows.append(verified(job))
    report()
assert len(rows)==len(jobs)==166
with zipfile.ZipFile(O/'archive.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in H.iterdir():
        if f.is_file() and f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,'original16/'+f.name)
    for f in O.iterdir():
        if f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(O/'archive.tmp') as z:assert z.testzip() is None
(O/'archive.tmp').replace(O/'h17_24576.zip')
(O/'FINISHED').write_text('166/166\n')
print('COMPLETE',O/'h17_24576.zip')


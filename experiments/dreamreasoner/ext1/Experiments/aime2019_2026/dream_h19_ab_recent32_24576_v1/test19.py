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
change('max_new_tokens=16384','max_new_tokens=24576')
change('intervened=branch["changed"]>0','intervened=bool(branch["changed"] or branch["token_changes"])')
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
            if run['name']=='B' and margin>=.01:
                ch=[h[j]]
                run['changed']+=1
        row.update(local=h[j],local_tokens=u[0,h].tolist(),local_probs=pp,margin=margin)
    # Keep original candidate list t intact, modify the actual sampling tensor.
    if 'local' in row:
        pos=ch[0]
        idx=h.index(pos)
        new=row['local_tokens'][idx]
        if new!=t[idx]:
            run['token_changes']+=1
            ids[0,pos]=new
    row.update(chosen=ch,committed=ids[0,ch].tolist(),position_changed=(ch!=q),
        token_changed=any(int(ids[0,k])!=t[h.index(k)] for k in ch),
        arm=run['name'],prompt_length=n)
    run['trace'].write(json.dumps(row,separators=(',',':'))+'\n')
    for k in ch:
        pos=b+k
        assert pos>=0 and pos not in run['tokens_by_pos']
        run['tokens_by_pos'][pos]=int(ids[0,k])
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
# Archived 24576 correctness, derived from verified extension report 2026-12-08.
# No loss of a previously correct answer, unchanged prefixes. No use in decoding.
fix24={'qumix_k4v4':{2038,2048,2061},'dllm_kvq_k4v4':{2024}}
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
        if i in fix24[m]:
            assert not ctrl['correct'] and len(ctrl['token_ids'])==16384
        for arm in ('A','B'):
            dest=O/f'{i}_{m}_{arm}.json'
            tr=dest.with_suffix('.jsonl.gz')
            base=dict(id=i,mode=m,arm=arm,cap=24576,
                control=int(bool(ctrl['correct']) or i in fix24[m]),
                control16=int(ctrl['correct']),control16_pred=ctrl['pred'],
                control16_length=len(ctrl['token_ids']),control_file=str(f),
                file=str(dest),trace=str(tr))
            jobs.append((c,item,prompt,key+arm,dest,tr,base))
assert len(jobs)==332
def verified(job):
    c,item,prompt,key,dest,tr,base=job
    d=p.read(dest)
    assert d['key']==key and d['trace_sha']==p.digest(tr.read_bytes()),dest
    assert d['correct']==(d['pred'] in c['gold']) and len(d['token_ids'])==d['length']
    assert d['changed']<=d['proposed']<=d['checks']<=d['passes']
    assert d['length']<=24576 and d['token_changes']<=d['checks']
    assert d['arm']=='B' or d['changed']==0
    assert all(d[k]==v for k,v in base.items())
    return {k:v for k,v in d.items() if k not in ('token_ids','text','gold')}
def report():
    if rows:
        with (O/'per_id.tmp').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=rows[0])
            w.writeheader();w.writerows(rows)
        (O/'per_id.tmp').replace(O/'per_id.csv')
    lines=[f'Checked {len(rows)}/332 | 83 IDs x 2 methods x A/B | max_new_tokens=24576']
    for m in modes:
        pairs={}
        for arm in ('A','B'):
            g=[x for x in rows if x['mode']==m and x['arm']==arm]
            pairs[arm]={x['id']:int(x['correct']) for x in g}
            def total(k):return sum(x[k] for x in g)
            fixed=[x['id'] for x in g if x['correct']>x['control']]
            lost=[x['id'] for x in g if x['correct']<x['control']]
            lines.append(f"{m} H19-{arm} {len(g)}/83 control24={total('control')} correct={total('correct')} fixed={fixed} spoiled={lost} checks={total('checks')} swaps={total('changed')} token_changes={total('token_changes')} native_nfe={total('nfe')} cycles={sum(x['cycle']>0 for x in g)}")
        a,b=pairs['A'],pairs['B']
        common=sorted(a.keys()&b.keys())
        lines.append(f"{m} paired={len(common)} B_wins={[i for i in common if b[i]>a[i]]} A_wins={[i for i in common if a[i]>b[i]]}")
    text=chr(10).join(lines)+chr(10)
    (O/'summary.tmp').write_text(text)
    (O/'summary.tmp').replace(O/'summary.txt')
    print(text,flush=True)
for job in jobs:
    if job[4].exists():rows.append(verified(job))
report()
if sys.argv[4]=='check':
    print('H19 CPU OK | 332 jobs | b32 greedy .9 cap24576 | top<=.60 gap<=.02 B margin>=.01')
    sys.exit()
assert sys.argv[4]=='run'
if len(rows)<332:
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,sha=p.load_qumix()
    assert sha==cal and not getattr(model.config,'use_sliding_window',False)
    write(O/f'runtime_{time.time_ns()}.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),uuid=os.getenv('CUDA_VISIBLE_DEVICES'),revision=p.REV,signature=sig,ids=ids))
for job in jobs:
    c,item,prompt,key,dest,tr,base=job
    if dest.exists():continue
    print('Starting',dest.name,flush=True)
    if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free. Resume later.')
    run=dict(name=base['arm'],token_changes=0,start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={})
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
    assert len(tokens)<=24576
    assert base['arm']=='B' or run['changed']==0
    with gzip.open(part,'rt') as fp:
        assert sum(1 for _ in fp)==run['passes']
    part.replace(tr)
    cap=dict(base)
    cap.update(res)
    cap.update(key=key,gold=c['gold'],token_ids=tokens,text=tok.decode(tokens,skip_special_tokens=True),
        cycle=cycle(tokens),seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),
        trace_sha=p.digest(tr.read_bytes()),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        prompt=prompt,model_revision=p.REV,signature=sig,**{k:run[k] for k in ('changed','proposed','checks','passes','token_changes')})
    write(dest,cap)
    rows.append(verified(job))
    report()
assert len(rows)==len(jobs)==332
with zipfile.ZipFile(O/'archive.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for f in O.iterdir():
        if f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(O/'archive.tmp') as z:assert z.testzip() is None
(O/'archive.tmp').replace(O/'h19.zip')
(O/'FINISHED').write_text('332/332\n')
print('COMPLETE',O/'h19.zip')


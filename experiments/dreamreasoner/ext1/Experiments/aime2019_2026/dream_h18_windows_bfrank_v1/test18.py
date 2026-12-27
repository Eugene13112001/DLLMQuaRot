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
change('for chunks in obs.raw: chunks.clear()', '''branch["recent"]=extend(branch.get("recent"),obs.raw)
                for chunks in obs.raw: chunks.clear()''')
change('            quant_cache=None\n','''            if not obs:
                branch["recent"]=[(l.keys[:,:,-256:].clone(),l.values[:,:,-256:].clone()) for l in cache.layers]
            quant_cache=None
''')
change('bf=native(block,**dict(kw,past_key_values=mirror)).logits','bf=probe32(native,block,qkw,branch["recent"],branch["window"])')
assert 'past_key_values=mirror' not in src
def extend(old,raw):
    result=[]
    for i,parts in enumerate(raw):
        pair=[]
        for j in (0,1):
            chunks=([old[i][j]] if old else [])+[part[j] for part in parts]
            pair.append(torch.cat(chunks,dim=2)[:,:,-256:].clone())
        result.append(tuple(pair))
    return result
def probe32(native,block,kw,recent,w):
    assert not kw['store_kv']
    layers=kw['past_key_values'].layers
    assert len(layers)==len(recent)
    saved=[]
    try:
        for l,pair in zip(layers,recent):
            for dst,v in zip((l.keys,l.values),pair):
                tail=dst[:,:,-w:]
                v=v[:,:,-w:]
                assert tail.shape==v.shape and v.shape[2]==min(w,dst.shape[2])
                saved.append((tail,tail.clone()))
                tail.copy_(v)
        return native(block,**kw).logits
    finally:
        for tail,v in saved:tail.copy_(v)
def record(take,args,check,start,step,n,run):
    b,s,q,_,ch,h,t,pr,bt,bp=json.loads(next(run['stream']))
    hidden,ids,prob=args[1:4]
    assert (b,s,q,h)==(start-n,step+1,p.ids_where(take),p.ids_where(hidden)),(b,s,'state')
    assert ids[0,h].tolist()==t and prob[0,h].tolist()==pr,(b,s,'Q drift')
    run['passes']+=1
    if b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60:
        gap=max(pr)-sorted(pr)[-2]
        def pick(x):return min(h,key=lambda k:(-x[h.index(k)],k not in q,k))
        assert pick(bp)==ch[0]
        event=dict(block=b,step=s,hidden=h,q=q[0],ref=ch[0],tokens=t,probs=pr,
                   ref_tokens=bt,ref_probs=bp,gap=gap,prefix=start,local={})
        for w in (32,128,256):
            run['window']=w
            u,v,_=check()
            pp=v[0,h].tolist()
            assert all(0<=x<=1 for x in pp)
            j=pick(pp)
            margin=max(pp)-sorted(pp)[-2]
            event['local'][str(w)]=dict(pos=j,margin=margin,probs=pp,tokens=u[0,h].tolist())
        run['events'].append(event)
    run['changed']+=int(q!=ch)
    for k in ch:run['tokens_by_pos'][b+k]=t[h.index(k)]
    z=torch.zeros_like(take)
    z[0,ch]=True
    return z
scope=dict(vars(p),record=record,extend=extend,probe32=probe32,SimpleNamespace=SimpleNamespace)
exec(compile(src,'recent_replay.py','exec'),scope)
(O/'recent_replay.py').write_text(src)
modes=['qumix_k4v4','dllm_kvq_k4v4']
policy=p.read(p.KV/'policy.json')
cal=p.digest((p.QM/'calibration_k4v4.pt').read_bytes())
assert policy['v_bits']==4
sig=p.digest(Path(p.kv.__file__).read_bytes()+(p.QM/'quant_runner_k4v4.py').read_bytes()+Path(__file__).read_bytes()+src.encode()+Path(p.__file__).read_bytes()+cal.encode()+(p.KV/'policy.json').read_bytes())
jobs=[]
for i in [*range(63,90),*range(2007,2035),*range(2037,2065)]:
    k=p.read(p.KV/f'kvq_{i}.json')
    q=p.read(p.QM/f'qumix_{i}.json')
    prompt=k['meta']['prompt']
    assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
    assert k['meta']['policy_hash']==p.digest((p.KV/'policy.json').read_bytes())
    for m in modes:
        c=dict(id=i,mode=m,gold=q['accepted_answers'],query_offsets=[])
        f=R/f'{i}_{m}_bf_rank.json'
        tr=f.with_suffix('.jsonl.gz')
        key=p.digest(sig.encode()+f.read_bytes()+tr.read_bytes())
        dest=O/f'{i}_{m}.json'
        if dest.exists():assert p.read(dest)['key']==key
        jobs.append((c,q if m==modes[0] else k,prompt,f,tr,key,dest))
assert len(jobs)==166
arms=['H17','A','B','C','D']
rows=[]
def summarize(d):
    e=d['events']
    for name,w in zip(arms,(32,32,32,128,256)):
        calls=swaps=fixed=spoiled=other=0
        for x in e:
            q=x['q'];ref=x['ref'];local=x['local'][str(w)]
            gate=name not in ('H17','A') or x['gap']<=.02
            calls+=gate
            accept=gate and (local['margin']>=.01 if name=='H17' else local['margin']>0)
            j=local['pos'] if accept else q
            swaps+=j!=q
            fixed+=q!=ref==j
            spoiled+=q==ref!=j
            other+=len({q,ref,j})==3
        assert swaps==fixed+spoiled+other
        rows.append(dict(id=d['id'],mode=d['mode'],arm=name,passes=d['passes'],events=len(e),
             calls=calls,swaps=swaps,fixed=fixed,spoiled=spoiled,other=other,net=fixed-spoiled,
             initial_errors=sum(x['q']!=x['ref'] for x in e)))
for *_,dest in jobs:
    if dest.exists():summarize(p.read(dest))
def report():
    if rows:
        with (O/'per_id.tmp').open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        (O/'per_id.tmp').replace(O/'per_id.csv')
    lines=[f'Checked {len(rows)//5}/166 | position agreement vs BF16, not answer accuracy']
    for m in modes:
        for name in arms:
            g=[x for x in rows if x['mode']==m and x['arm']==name]
            if g:lines.append(m+' '+name+' '+' '.join(f'{k}={sum(x[k] for x in g)}' for k in ('events','calls','swaps','fixed','spoiled','other','net')))
    text='\n'.join(lines)
    print(text,flush=True)
    (O/'summary.tmp').write_text(text+'\n')
    (O/'summary.tmp').replace(O/'summary.txt')

report()
if sys.argv[4]=='check':sys.exit()
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
qm,params,sha=p.load_qumix()
assert sha==cal
for c,item,prompt,f,tr,key,dest in jobs:
    if dest.exists():continue
    import shutil
    if shutil.disk_usage(O).free<2**31:raise RuntimeError('Free space below 2 GiB; resume later')
    print('Starting',dest.name,flush=True)
    ref=p.read(f)
    run=dict(name='bf_rank',start=-1,step=-1,changed=0,tokens_by_pos={},events=[],passes=0)
    with gzip.open(tr) as stream:
        run['stream']=stream
        scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
        assert not stream.read(1)
    assert run['tokens']==ref['token_ids'] and run['passes']==ref['stats']['bf_calls']
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(**c,key=key,trace=str(tr),passes=run['passes'],events=run['events'])))
    tmp.replace(dest)
    summarize(p.read(dest))
    report()
assert len(rows)==830
with zipfile.ZipFile(O/'archive.tmp','w',zipfile.ZIP_DEFLATED) as z:
    for f in O.iterdir():
        if f.suffix in ('.json','.py','.csv','.txt'):z.write(f,f.name)
with zipfile.ZipFile(O/'archive.tmp') as z:assert z.testzip() is None
(O/'archive.tmp').replace(O/'h18.zip')
(O/'FINISHED').write_text('166/166\n')

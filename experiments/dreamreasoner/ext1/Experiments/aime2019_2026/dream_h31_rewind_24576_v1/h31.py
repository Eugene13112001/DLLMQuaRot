import csv,sys,json,os,time,gzip,hashlib,math,shutil,random,subprocess,importlib,zipfile
from pathlib import Path
from types import SimpleNamespace
O,A,R=map(Path,sys.argv[1:4])
B=O.parent; S=O/'source';S.mkdir(exist_ok=True)
H=B/'dream_h17_recent32_margin01_24576_v1'
U=B/'dream_omni30_k4v4_h17_h21_24576_v1'
V=B/'omni_math_cpu_v1/run_20261220_082447_ksOEgB/venv/bin/python'
sys.path.insert(0,str(A))
import probe as p
import torch
read=lambda f:json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,b):
    t=f.with_name(f.name+'.tmp');t.write_bytes(b);t.replace(f)
def encode(x):return json.dumps(x,ensure_ascii=False,sort_keys=True).encode()
def freeze(f,b):
    if f.exists():assert f.read_bytes()==b,f
    else:save(f,b)
def lines(f):
    with gzip.open(f,'rt') as h:
        for l in h:yield json.loads(l)
def trace(f):return f.with_suffix('.jsonl.gz')
def grade(prompt,raw,gold):
    return json.loads(subprocess.check_output([str(V),'-I',str(O/'judge.py'),'grade'],input=encode([prompt,raw,gold])))
def copy(f,name=None):
    freeze(S/(name or f.name),f.read_bytes())
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
policy=read(p.KV/'policy.json')
cal=sha(p.QM/'calibration_k4v4.pt')
assert policy['v_bits']==4 and read(U/'protocol.json')['cal']==cal
assert grade('','\\boxed{144}','144')[1]==1
for f in [A/'probe.py',U/'grade.py',U/'plan.json',U/'per_id.csv',U/'engine.py',H/'extend17.py',p.KV/'policy.json',Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py']:copy(f)
freeze(O/'protocol.json',encode(dict(code=sha(Path(__file__)),judge=sha(O/'judge.py'),model=str(p.MODEL),revision=str(p.REV),cal=cal,torch=str(torch.__version__),cap=24576,engine=sha(U/'engine.py'),probe=sha(A/'probe.py'))))
sig=sha(O/'protocol.json')
def detect(x):
    # First fully observed suffix, then shortest matching period. Zero-based, end exclusive.
    for end in range(256,len(x)+1):
        for period in range(1,min(256,end//3)+1):
            if x[end-1]!=x[end-period-1]:continue
            lo=end-max(256,3*period)
            if x[lo:end-period]==x[lo+period:end]:
                while lo and x[lo-1]==x[lo+period-1]:lo-=1
                return lo,end,period
    return None
def terminal(t):
    for k in range(1,min(256,len(t)//3)+1):
        n=max(64,3*k)
        if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
    return 0
def choose(row,r,t):
    h=row['hidden'];q=row['q'];s=row['probs'];base=row['chosen'];b=row['block']
    if r['edits'] or not r['rollback']<=b<r['trigger'] or len(q)!=1 or len(h)<2 or max(s)>.60:return base
    assert len(base)==1
    alt=sorted((k for k in h if k not in base),key=lambda k:(-s[h.index(k)],k))
    a=r['strategy']
    if a=='Late' and len(h)>8:return base
    if a=='Distant':alt=[k for k in alt if abs(k-base[0])>=8]
    if a=='SameToken':alt=[k for k in alt if row['tokens'][h.index(k)]==t[b+k]]
    if not alt:return base
    return [random.Random(r['seed']).choice(alt)]

def decision31(row,r,t,n):
    ch=row['chosen'];b=row['block'];a=r['arm']
    if b<r['rollback']:return ch
    if a=='FirstOff':return row['q'] if n>=r['target'] else ch
    if a=='LastUndo':return row['q'] if n==r['target'] else ch
    if a=='TwoOff':return row['q'] if b<r['trigger'] else ch
    return choose(row,r,t)
def update(row,r):
    n=r['passes'];base=row['chosen'];plan=r['plan']
    if not r['edits']:
        x=r['ref'][n-1]
        assert all(x[k]==row[k] for k in ('block','step','hidden','q','chosen','tokens')),(n,'prefix drift')
        if n==plan['first']:assert x['probs']==row['probs'],(n,'probability drift')
    ch=decision31(row,dict(plan,edits=r['edits']),r['original'],n)
    if ch!=base:
        assert len(ch)==len(base)==1
        if not r['edits']:assert n==plan['first'] and ch==plan['choice']
        r['edits']+=1
    row['h17']=base;row['chosen']=ch
    r['changed']+=int(ch!=row['q'])
    return ch
kv=p.kv;decision=p.decision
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
    if run["name"]=="h17" and b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02:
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

        row.update(local=h[j],local_tokens=u[0,h].tolist(),local_probs=pp,margin=margin)
    row['chosen']=ch
    ch=update(row,run)
    if run['passes']==1:run['first']=row
    run['trace'].write(json.dumps(row,separators=(',',':'))+'\n')
    for k in ch:
        pos=b+k
        assert pos>=0 and pos not in run['tokens_by_pos']
        run['tokens_by_pos'][pos]=t[h.index(k)]
    if q==ch:return take
    z=torch.zeros_like(take)
    z[0,ch]=True
    return z
@torch.inference_mode()
def replay(model,tok,gen,c,policy,qmodule,params,source,branch=None):
    prompt=source
    prompt_ids=tok(prompt,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    n=prompt_ids.shape[1]
    native=model.forward
    quant_cache=mirror=None
    hooks=[]
    is_qm=c["mode"]=="qumix_k4v4"
    obs=qmodule.Observer(model,params,n,set()) if is_qm else None
    if obs:
        obs.inspect=lambda *args: None
        hooks=[l.self_attn.k_norm.register_forward_hook(obs.capture(i)) for i,l in enumerate(model.model.layers)]
    mask=model.config.mask_token_id
    target={n+i for i in c["query_offsets"]}
    states=[]
    branch_event=None
    active_start=-1
    step=-1
    latest=None
    intervened=False
    def observe(block,**kw):
        nonlocal mirror,quant_cache,active_start,step,latest,branch_event,intervened
        cache=kw["past_key_values"]
        if mirror is None:
            mirror=False
        start=int(kw["position_ids"][0,0])
        if start!=active_start:
            active_start,step=start,-1
        if kw["store_kv"]:
            if c["mode"]=="bf16":return native(block,**kw)
            if obs:
                result=obs(block,**kw)
                # The independent exact mirror replaces this archive diagnostic buffer.
                if branch["name"]=="h17":branch["recent"]=[tuple(v[:,:,-32:].clone() for v in x[-1]) for x in obs.raw]
                for chunks in obs.raw: chunks.clear()
            elif quant_cache is not None:
                result=native(block,**dict(kw,past_key_values=quant_cache))
                for i,l in enumerate(quant_cache.layers):
                    cache.update(l.keys[:,:,start:],l.values[:,:,start:],i)
            else:
                result=native(block,**kw)
            if not obs and branch["name"]=="h17":
                branch["recent"]=[(l.keys[:,:,-32:].clone(),l.values[:,:,-32:].clone()) for l in cache.layers]
            quant_cache=None
            return result
        step+=1
        if branch and (start,step)==(branch["start"],branch["step"]):
            assert block[0].tolist()==branch["state"]
        if c["mode"]=="bf16":return native(block,**kw)
        if not obs and quant_cache is None and start:
            quant_cache=kv.quantized_cache(model,native,block,kw,policy)
        qkw=dict(kw,past_key_values=quant_cache if quant_cache is not None else cache)
        result=native(block,**qkw)
        def check_bf():
            bf=probe32(native,block,qkw,branch["recent"])
            return decision(diagnostic,bf,block,mask,step)
        latest=check_bf
        return result

    select=gen._select_transfer_index
    def verify_or_hold(*args,**kw):
        nonlocal intervened
        take=select(*args,**kw)
        take=record(take,args,latest,active_start,step,n,branch)
        intervened=branch["changed"]>0
        return take
    generator=gen
    diagnostic=SimpleNamespace(**vars(gen))
    model.forward=observe
    generator._select_transfer_index=verify_or_hold
    try:
        res=model.block_diffusion_generate(input_ids=prompt_ids,max_new_tokens=branch['limit'],block_length=32,
                temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        generator._select_transfer_index=select
        model.forward=native
        for h in hooks: h.remove()
    tokens=res.sequences[0,n:].tolist()
    eos=model.config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    tokens=tokens[:next((j for j,t in enumerate(tokens) if t in stops),len(tokens))]
    assert all(branch["tokens_by_pos"].get(i)==t for i,t in enumerate(tokens))
    return dict(token_ids=tokens,length=len(tokens),nfe=int(res.nfe),eos=len(tokens)<res.sequences.shape[1]-n)

with (U/'per_id.csv').open(encoding='utf-8-sig') as fp:
    grades={(int(x['id']),x['arm']):x for x in csv.DictReader(fp)}
cases=[('omni',1074,'dllm_kvq_k4v4'),('omni',1650,'dllm_kvq_k4v4'),('aime',2046,'qumix_k4v4'),('aime',89,'dllm_kvq_k4v4')]
arms=['TwoOff','LastUndo','FirstOff','Random','Late','Distant','SameToken']
jobs=[];inputs={}
for ds,i,m in cases:
    key=f'{ds}_{i}_{m}';stem=f'{i}_{m}'
    if ds=='omni':
        f=U/(stem+'_h17.json');c=U/(stem+'_control.json')
        z=read(U/'plan.json')[str(i)];prompt=z['prompt'];gold=z['gold'];after=None
        assert grades[i,m+'_control']['correct']=='1' and grades[i,m+'_h17']['correct']=='0'
        assert sha(trace(c))==read(c)['trace_sha']
    else:
        f=H/(stem+'.json');c=R/(stem+'_control.json')
        k=read(p.KV/f'kvq_{i}.json');q=read(p.QM/f'qumix_{i}.json')
        prompt=k['meta']['prompt'];gold=q['accepted_answers']
        after=q['after_think'] if m.startswith('qumix') else k['meta']['after_think']
        assert read(c)['correct'] and not read(f)['correct']
        assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
        assert k['meta']['policy_hash']==sha(p.KV/'policy.json')
    for file in (f,c,trace(f),trace(c)):copy(file,ds+'_'+file.name)
    base=read(f);t=base['token_ids'];control=read(c)['token_ids']
    assert len(t)==24576 and terminal(t) and not terminal(control) and sha(trace(f))==base['trace_sha']
    onset,end,period=detect(t)
    off=next(lines(trace(f)))['block']
    def floor(v):return off+32*((v-off)//32)
    trigger=min(24576,floor(end-1)+32)
    hist=[]
    for x in lines(trace(f)):
        if x['block']>=trigger:break
        hist.append(x)
    swaps=[(n,x['block']) for n,x in enumerate(hist,1) if x['chosen']!=x['q']]
    assert swaps,(key,'no swap before detection')
    inputs[key]=(t,control,prompt,gold,after,f)
    for a in arms:
        rb=floor(onset)-64;target=0
        if a in ('FirstOff','LastUndo'):target,rb=swaps[0 if a=='FirstOff' else -1]
        rb=max(0,rb)
        limit=24576-(trigger-rb)
        assert 0<limit<=24576 and rb<trigger
        r=dict(key=key,id=i,ds=ds,mode=m,arm=a,strategy=a,seed=f'H29-v1:{i}:{m}',target=target,
          onset=onset,period=period,detected=end,trigger=trigger,rollback=rb,discarded=trigger-rb,limit=limit,
          first=0,choice=[],source_sha=sha(f),trace_source_sha=sha(trace(f)),control_length=len(control),
          discarded_passes=sum(x['block']>=rb for x in hist),discarded_checks=sum(x['block']>=rb and 'local' in x for x in hist))
        for n,x in enumerate(hist,1):
            ch=decision31(x,dict(r,edits=0),t,n)
            if ch!=x['chosen']:
                r.update(first=n,choice=ch,position=x['block']+ch[0],old_position=x['block']+x['chosen'][0]);break
        if target:assert r['first']==target
        jobs.append(r)
    print(key,'trigger',trigger,'swaps',swaps,'edits',[x['first'] for x in jobs[-7:]])
freeze(O/'plan.json',encode(jobs))
rows=[]
def result(r):return O/(r['key']+'_'+r['arm']+'.json')
def verify(r):
    f=result(r);g=trace(f);d=read(f);out=d['token_ids'];t,control,*_=inputs[r['key']]
    assert all(d[k]==v for k,v in r.items()) and d['protocol']==sig and d['trace_sha']==sha(g)
    assert d['spent']==len(out)+r['discarded']<=24576 and out[:r['rollback']]==t[:r['rollback']]
    assert d['terminal']==terminal(out)
    changes=[];n=0
    for n,x in enumerate(lines(g),1):
        if x['chosen']!=x['h17']:changes.append((n,x['chosen']))
        for k in x['chosen']:
            j=x['block']+k
            if j<len(out):assert j>=0 and out[j]==x['tokens'][x['hidden'].index(k)]
    assert n==d['passes'] and len(changes)==d['edits']
    if r['first']:assert changes[0]==(r['first'],r['choice'])
    else:assert not changes
    if r['arm'] not in ['FirstOff','TwoOff']:assert len(changes)<=1
    rows.append({k:v for k,v in d.items() if k not in ('prompt','raw_text','text','token_ids')})
def report():
    if rows:
        with (O/'tmp.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
            w.writeheader();w.writerows(rows)
        (O/'tmp.csv').replace(O/'per_id.csv')
    s=[f'Checked {len(rows)}/28 | remaining {28-len(rows)} | shared cap 24576']
    for a in arms:
        v=[x for x in rows if x['arm']==a]
        s.append(f"{a} {len(v)}/4 no_edit={sum(not x['edits'] for x in v)} terminal={sum(bool(x['terminal']) for x in v)} correct={[x['key'] for x in v if x['correct']]}")
    msg='\n'.join(s)+'\n';save(O/'summary.txt',msg.encode());print(msg,flush=True)

def execute(r,check):
    f=result(r);g=trace(f);t,control,prompt,gold,after,source=inputs[r['key']]
    if f.exists():verify(r);return True
    via='gpu';reuse=None
    if not r['first']:via='no_edit'
    elif r['ds']=='aime' and r['arm'] not in ['FirstOff','LastUndo']:
        a=r['arm'];prev='dream_h29_rewind_24576_v1' if a in ['TwoOff','Random'] else 'dream_h30_rewind_24576_v1'
        old=B/prev/(str(r['id'])+'_'+r['mode']+'_'+{'TwoOff':'A','Random':'Random'}.get(a,a+'0')+'.json')
        if old.exists():
            d=read(old)
            if all(d[k]==r[k] for k in ('rollback','trigger','limit','seed')) and d['expected_first']==r['first'] and d['expected_choice']==r['choice']:
                assert d['trace_sha']==sha(trace(old))
                via=str(old);reuse=d;copy(old,'from_'+old.name)
    if via=='gpu' and check:return False
    part=O/(g.name+f'.{time.time_ns()}.part')
    start=time.monotonic();nfe=None;peak=None
    if reuse:
        shutil.copyfile(trace(old),part);out=reuse['token_ids']
    elif via=='no_edit':
        out=t[:r['limit']]
        with gzip.open(part,'wt') as h:
            for x in lines(trace(source)):
                if x['block']>=len(out):break
                x['h17']=x['chosen'];print(json.dumps(x),file=h)
    else:
        from itertools import islice
        run=dict(name='h17',start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={},edits=0,
            original=t,ref=list(islice(lines(trace(source)),r['first'])),plan=r,limit=r['limit'])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        with gzip.open(part,'wt',compresslevel=2) as fp:
            run['trace']=fp
            res=replay(model,tok,gen,dict(mode=r['mode'],query_offsets=[]),policy['policy'],qm,params,prompt,branch=run)
        torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()
        out=res['token_ids'];nfe=res['nfe']
        assert len(out)<=r['limit'] and run['edits']
    text=tok.decode(out,skip_special_tokens=True);raw=tok.decode(out,skip_special_tokens=False)
    if r['ds']=='omni':pred,correct,status=grade(prompt,raw,gold)
    else:
        pred=p.answer(text,after);correct=int(pred in gold);status='aime'
    passes=checks=edits=0
    for x in lines(part):
        passes+=1;checks+=int('local' in x);edits+=int(x['chosen']!=x['h17'])
    d=dict(r,protocol=sig,via=via,token_ids=out,text=text,raw_text=raw,prompt=prompt,gold=gold,pred=pred,correct=correct,grade_status=status,
        length=len(out),spent=len(out)+r['discarded'],terminal=terminal(out),same_control=out==control,
        first_diff=next((j for j,(a,b) in enumerate(zip(t,out)) if a!=b),None),edits=edits,passes=passes,checks=checks,
        logical_nfe=passes+checks+r['discarded_passes']+r['discarded_checks'],replay_nfe=nfe,peak_bytes=peak,
        seconds=time.monotonic()-start,gpu=os.environ.get('CUDA_VISIBLE_DEVICES') if via=='gpu' else None,trace_sha=sha(part))
    if g.exists():g.rename(O/(g.name+f'.{time.time_ns()}.orphan'))
    part.replace(g);save(f,encode(d));verify(r);return True
pending=[r for r in jobs if not execute(r,True)]
report()
if pending and sys.argv[4]=='check':
    print('H31 CPU OK | need GPU',len(pending));sys.exit()
if pending:
    assert sys.argv[4]=='run' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,ck=p.load_qumix()
    assert ck==cal and not getattr(model.config,'use_sliding_window',False)
    for r in pending:
        if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
        print('Starting',r['key'],r['arm'],flush=True)
        assert execute(r,False);report()
assert len(rows)==28
tmp=O/'archive.tmp'
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    sums={}
    for f in sorted(O.rglob('*')):
        if f.is_file() and f.suffix in ('.gz','.json','.csv','.txt','.log','.py','.sh'):
            name=f.relative_to(O).as_posix();data=f.read_bytes()
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
            sums[name]=hashlib.sha256(data).hexdigest()
    z.writestr('manifest.json',encode(sums))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
archive=O/'h31.zip';tmp.replace(archive)
checksum=sha(archive)
save(O/'h31.zip.sha256',(checksum+'  h31.zip\n').encode())
save(O/'FINISHED',encode(dict(checked=len(rows),sha256=checksum)))
print('COMPLETE',archive,checksum)

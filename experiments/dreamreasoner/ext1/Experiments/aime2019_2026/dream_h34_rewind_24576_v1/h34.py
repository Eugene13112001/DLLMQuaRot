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
def update(row,r):
    n=r['passes'];base=row['chosen'];plan=r['plan']
    if not r['edits']:
        x=r['ref'][n-1]
        assert all(x[k]==row[k] for k in ('block','step','hidden','q','chosen','tokens')),(n,'prefix drift')
        if n==plan['first']:assert x['probs']==row['probs'],(n,'probability drift')
    ch=plan['choice'] if n==plan['first'] else base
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
modes=['qumix_k4v4','dllm_kvq_k4v4']
arms=list('ABCD')
import io
offline=B/'h34_cpu_20261221_214220_DkMBzP.zip'
assert sha(offline)=='a3ed453560f65da2e27d81a41cc8ef0a017833402812f17ce8d41f0d41f36c42'
with zipfile.ZipFile(offline) as z:
    def csvread(n):
        data=z.read(n);freeze(S/n,data)
        return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    unique=csvread('unique.csv')
    lookup={(v['key'],v['rule']):v for v in csvread('policy.csv') if int(v['reference'])}
refs={v['key']:v for v in unique if 'H32/'+v['key']+'_Random' in v['aliases'].split()}
assert len(refs)==19 and len(lookup)==57 and len(unique)==168
index={(v['comparison'],int(v['position'])):v for v in unique if v['kind']=='single'}
assert len(index)==155
def compact(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def digest(x):return hashlib.sha256(x).hexdigest()
archives={}
def fetch(v):
    study=v['study'];stem=v['name'].split('/')[1]
    if study not in archives:archives[study]=zipfile.ZipFile(B/f'dream_h{study}_rewind_24576_v1'/f'h{study}.zip')
    z=archives[study];raw=z.read(stem+'.json');blob=z.read(stem+'.jsonl.gz')
    assert digest(raw)==v['json_sha'] and digest(blob)==v['trace_sha']
    return json.loads(raw),blob
inventory=[];cases=[];jobs=[];inputs={}
for ds,root,count in [('aime',H,83),('omni',U,30)]:
    cohorts=[]
    for m in modes:
        suffix='_'+m+('_h17' if ds=='omni' else '')+'.json'
        found={int(f.name[:-len(suffix)]):f for f in root.glob('*'+suffix) if f.name[:-len(suffix)].isdigit()}
        assert len(found)==count,(ds,m,len(found))
        cohorts.append(set(found))
        for i,f in sorted(found.items()):
            d=read(f);t=d['token_ids']
            assert 0<len(t)<=24576 and len(t)==d['length'] and trace(f).is_file()
            if ds=='omni':assert d['arm']==m+'_h17' and int(d['id'])==i
            else:assert d['mode']==m and int(d['id'])==i
            k=terminal(t)
            inventory.append(dict(ds=ds,mode=m,id=i,length=len(t),terminal=k,sha=sha(f)))
            if k:cases.append((ds,i,m))
        print(ds,m,'checked',count,'terminal',sum(bool(v['terminal']) for v in inventory if v['ds']==ds and v['mode']==m))
    assert cohorts[0]==cohorts[1]
freeze(O/'inventory.json',encode(inventory))
assert cases
def short_repeat(t,onset):
    # Earlier exact suffix, >=64 tokens AND >=3 repeats; only observed prefix.
    lo=max(0,onset-2048)
    for end in range(lo+64,onset+1):
        for k in range(1,min(64,(end-lo)//3)+1):
            n=max(64,3*k)
            if t[end-1]!=t[end-1-k] or t[end-n:end-k]!=t[end-n+k:end]:continue
            j=end-n
            while j>lo and t[j-1]==t[j+k-1]:j-=1
            return j,k
    return None,None
def candidates(x):
    h=x['hidden'];s=x['probs']
    if len(x['q'])!=1 or len(h)<2 or max(s)>.60:return []
    assert len(x['chosen'])==1
    return sorted(h,key=lambda k:(-s[h.index(k)],k!=x['q'][0],k))
def target(hist,rb,onset,trigger):
    first=None
    for j,x in enumerate(hist,1):
        if not rb<=x['block']<trigger:continue
        order=candidates(x)
        if not order:continue
        if first is None:first=j
        if any(x['block']+v<onset and v not in x['chosen'] for v in order):return j
    return first or 0
for ds,i,m in cases:
    key=f'{ds}_{i}_{m}';stem=f'{i}_{m}'
    if ds=='omni':
        f=U/(stem+'_h17.json');c=U/(stem+'_control.json')
        z=read(U/'plan.json')[str(i)];prompt=z['prompt'];gold=z['gold'];after=None
        assert sha(trace(c))==read(c)['trace_sha']
    else:
        f=H/(stem+'.json');c=R/(stem+'_control.json')
        k=read(p.KV/f'kvq_{i}.json');q=read(p.QM/f'qumix_{i}.json')
        prompt=k['meta']['prompt'];gold=q['accepted_answers']
        after=q['after_think'] if m.startswith('qumix') else k['meta']['after_think']
        assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
        assert k['meta']['policy_hash']==sha(p.KV/'policy.json')
    for file in (f,c,trace(f),trace(c)):copy(file,ds+'_'+file.name)
    base=read(f);t=base['token_ids'];control=read(c)['token_ids']
    assert sha(trace(f))==base['trace_sha']
    match=detect(t)
    off=next(lines(trace(f)))['block']
    def floor(v):return off+32*((v-off)//32)
    if match:
        onset,end,period=match
        trigger=min(len(t),floor(end-1)+32)
    else:
        onset=end=trigger=len(t);period=0
    hist=[]
    for x in lines(trace(f)):
        if x['block']>=trigger:break
        hist.append(x)
    inputs[key]=(t,control,prompt,gold,after,f)
    early,short_k=short_repeat(t,onset) if match else (None,None)
    def rewind(v):return max(0,floor(v)-64)
    rb0=rewind(onset)
    active=bool(match and trigger<24576)
    common=target(hist,rb0,onset,trigger) if active else 0
    known={}
    for a in arms:
        rb=rb0;j=common;anchor=onset
        if a=='EarlyRewind' and early is not None and rewind(early)<rb0 and active:
            rb=rewind(early);anchor=early
            j=target(hist,rb,anchor,trigger)
        if not active:rb=trigger
        # The model accepts whole B32 budgets. Never round up.
        limit=24576-(trigger-rb)
        if active:limit-=limit%32
        assert 0<limit<=24576 and (not j or hist[j-1]['block']<limit)
        r=dict(key=key,id=i,ds=ds,mode=m,arm=a,strategy='H34-'+a,target=j,
          onset=onset,period=period,detected=end,trigger=trigger,rollback=rb,discarded=trigger-rb,limit=limit,
          short_onset=early,short_period=short_k,anchor=anchor,earlier_window=rb<rb0,
          first=0,choice=[],source_sha=sha(f),trace_source_sha=base['trace_sha'],control_length=len(control),
          discarded_passes=sum(x['block']>=rb for x in hist),discarded_checks=sum(x['block']>=rb and 'local' in x for x in hist))
        r['reason']='no_trigger' if not match else 'budget_exhausted' if not active else 'no_eligible_pass'
        if j:
            x=hist[j-1];order=candidates(x);b=x['block'];h=x['hidden'];v=x['chosen'][0]
            alt=[k for k in order if k!=v]
            before=[k for k in alt if b+k<onset]
            def rank34(k):return order.index(k)+1
            def rel34(k):return (abs(5*rank34(k)-2*len(h)),rank34(k),k)
            far9=[k for k in alt if abs(k-v)>=9]
            far17=[k for k in alt if abs(k-v)>=17]
            if a=='A':pick=min(alt,key=lambda k:(abs(rank34(k)-10),rank34(k)))
            elif a=='B':pick=min(alt,key=rel34)
            elif a=='C':pick=min(far9 or alt,key=rel34)
            else:pick=far17[0] if far17 else min(alt,key=lambda k:(-abs(k-v),rank34(k)))
            ref=refs[key]
            assert ref['state']==digest(compact(x)) and ref['source_tokens']==digest(compact(t)),key
            assert (j,rb,limit,trigger-rb)==tuple(int(ref[k]) for k in ('first','rollback','limit','discarded'))
            hit=index.get((ref['comparison'],b+pick))
            if a!='D':
                item=lookup[key,a]
                assert int(item['position'])==b+pick and item['uid']==(hit['uid'] if hit else ''),(key,a)
            r.update(distance=abs(pick-v),fallback=(a=='C' and not far9 or a=='D' and not far17),
                random_correct=int(ref['correct']),random_position=int(ref['position']),random_loop=int(ref['loop']),
                comparison=ref['comparison'],previous=hit['name'] if hit else '')
            r.update(block=b,step=x['step'],position=b+pick,old_position=b+v,rank=order.index(pick)+1,
                hidden=len(h),prob=x['probs'][h.index(pick)],candidate=x['tokens'][h.index(pick)],
                state_sha=hashlib.sha256(encode(x)).hexdigest(),native=b+x['q'][0],available_before=len(before))
            r['reason']='edit' if pick!=v else 'no_before' if a=='RandomBefore' else 'already_chosen'
            if pick!=v:r.update(first=j,choice=[pick])
        ident=(rb,limit,r['first'],tuple(r['choice']))
        r['copy_arm']=known.get(ident,'')
        known.setdefault(ident,a)
        jobs.append(r)
    assert common and len({(v['target'],v['state_sha'],v['limit']) for v in jobs[-4:]})==1
    print(key,'onset',onset,'early',early,'pass',common,'choices',[v.get('position') for v in jobs[-4:]],flush=True)


assert len(jobs)==76
assert len({(r['key'],r['position']) for r in jobs if not r['previous'] and r['arm']!='D'})==22
freeze(O/'plan.json',encode(jobs))
print('H34 existing results',sum(bool(r['previous']) for r in jobs),'unique new runs',sum(not r['previous'] and not r['copy_arm'] for r in jobs),flush=True)
rows=[]
def result(r):return O/(r['key']+'_'+r['arm']+'.json')
def verify(r):
    f=result(r);g=trace(f);d=read(f);out=d['token_ids'];t,control,*_=inputs[r['key']]
    assert all(d[k]==v for k,v in r.items()) and d['protocol']==sig and d['trace_sha']==sha(g)
    assert d['spent']==len(out)+r['discarded']<=24576 and out[:r['rollback']]==t[:r['rollback']]
    assert d['terminal']==terminal(out)
    assert d['cut_terminal']==terminal(t[:r['limit']]) and d['same_prefix']==(out==t[:r['limit']])
    assert d['escape_vs_cut']==int(bool(d['edits'] and not d['same_prefix'] and d['cut_terminal'] and not d['terminal']))
    changes=[];n=0
    for n,x in enumerate(lines(g),1):
        if n==r['target']:
            state={k:v for k,v in x.items() if k!='h17'}
            state['chosen']=x['h17']
            assert hashlib.sha256(encode(state)).hexdigest()==r['state_sha'],(f,'state drift')
        if x['chosen']!=x['h17']:changes.append((n,x['chosen']))
        for k in x['chosen']:
            j=x['block']+k
            if j<len(out):assert j>=0 and out[j]==x['tokens'][x['hidden'].index(k)]
    assert n==d['passes'] and len(changes)==d['edits']
    if r['first']:assert changes[0]==(r['first'],r['choice'])
    else:assert not changes
    assert len(changes)<=1
    rows.append({k:v for k,v in d.items() if k not in ('prompt','raw_text','text','token_ids')})
def report():
    if rows:
        with (O/'tmp.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
            w.writeheader();w.writerows(rows)
        (O/'tmp.csv').replace(O/'per_id.csv')
    s=[f'Checked {len(rows)}/{len(jobs)} | remaining {len(jobs)-len(rows)} | shared cap 24576']
    for a in arms:
        v=[x for x in rows if x['arm']==a]
        s.append(f"{a} {len(v)}/{len(cases)} no_edit={sum(not x['edits'] for x in v)} cut_without_repeat={sum(x['cut_no_terminal'] for x in v)} escape_vs_cut={sum(x['escape_vs_cut'] for x in v)} terminal={sum(bool(x['terminal']) for x in v)} correct={[x['key'] for x in v if x['correct']]}")
    for ds in ['aime','omni']:
        for m in modes:
            for a in arms:
                v=[x for x in rows if (x['ds'],x['mode'],x['arm'])==(ds,m,a)]
                if v:s.append(f"{ds} {m} {a} n={len(v)} correct={sum(x['correct'] for x in v)} terminal={sum(bool(x['terminal']) for x in v)}")
    for a in arms:
        v=[x for x in rows if x['arm']==a]
        s.append(f"{a} paired {len(v)} correct={sum(x['correct'] for x in v)} Random={sum(x['random_correct'] for x in v)} W/L={sum(x['correct']>x['random_correct'] for x in v)}/{sum(x['correct']<x['random_correct'] for x in v)} fallback={sum(x['fallback'] for x in v)}")
    s.append(f"New GPU={sum(x['via']=='gpu' for x in rows)} copies={sum(x['via'].startswith('same:') for x in rows)} reused directly={sum(x['via'].startswith('H') for x in rows)}")
    msg='\n'.join(s)+'\n';save(O/'summary.txt',msg.encode());print(msg,flush=True)

def execute(r,check):
    f=result(r);g=trace(f);t,control,prompt,gold,after,source=inputs[r['key']]
    if f.exists():verify(r);return True
    via='gpu';reuse=None
    if not r['first']:via='no_edit'
    elif r['copy_arm']:
        old=result(dict(r,arm=r['copy_arm']))
        if not old.exists():return False
        reuse=read(old);via='same:'+old.name
        assert reuse['protocol']==sig and reuse['trace_sha']==sha(trace(old))
    else:
        if r['previous']:
            item=index[r['comparison'],r['position']]
            reuse,blob=fetch(item)
            assert reuse['edits']==1 and reuse['prompt']==prompt
            assert all(reuse[k]==r[k] for k in ('rollback','trigger','limit','id','mode'))
            assert reuse.get('expected_first',reuse.get('first'))==r['first']
            assert reuse.get('expected_choice',reuse.get('choice'))==r['choice']
            via=r['previous']
            freeze(S/('prior_'+via.replace('/','_')+'.json'),encode(reuse))
    if via=='gpu' and check:return False
    part=O/(g.name+f'.{time.time_ns()}.part')
    start=time.monotonic();nfe=None;peak=None
    if reuse:
        if r['copy_arm']:shutil.copyfile(trace(old),part)
        else:part.write_bytes(blob)
        out=reuse['token_ids']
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
    if r['first']:
        assert edits==1 and out[:r['rollback']]==t[:r['rollback']]
    baseline=t[:r['limit']]
    cut_terminal=terminal(baseline)
    same_prefix=(out==baseline)
    if not edits:assert same_prefix
    if r['previous']:
        assert int(correct)==int(index[r['comparison'],r['position']]['correct']),(r['key'],'grading drift')
    d=dict(r,protocol=sig,cut_terminal=cut_terminal,cut_no_terminal=int(not cut_terminal),same_prefix=same_prefix,
        escape_vs_cut=int(bool(edits and not same_prefix and cut_terminal and not terminal(out))),control_maybe_truncated=len(control)==16384,via=via,token_ids=out,text=text,raw_text=raw,prompt=prompt,gold=gold,pred=pred,correct=correct,grade_status=status,
        length=len(out),spent=len(out)+r['discarded'],terminal=terminal(out),same_control=out==control,
        first_diff=next((j for j,(a,b) in enumerate(zip(t,out)) if a!=b),None),edits=edits,passes=passes,checks=checks,
        logical_nfe=passes+checks+r['discarded_passes']+r['discarded_checks'],replay_nfe=nfe,peak_bytes=peak,
        seconds=time.monotonic()-start,gpu=os.environ.get('CUDA_VISIBLE_DEVICES') if via=='gpu' else None,trace_sha=sha(part))
    if g.exists():g.rename(O/(g.name+f'.{time.time_ns()}.orphan'))
    part.replace(g);save(f,encode(d));verify(r);return True
pending=[r for r in jobs if not execute(r,True)]
report()
if pending and sys.argv[4]=='check':
    print('H34 CPU OK | GPU upper bound',sum(not r['copy_arm'] for r in pending),'pending incl copies',len(pending));sys.exit()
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
assert len(rows)==len(jobs)
for ds in ['aime','omni']:
    for m in modes:
        for a in arms:
            v=[x for x in rows if (x['ds'],x['mode'],x['arm'])==(ds,m,a)]
            print(ds,m,a,len(v),'correct',sum(x['correct'] for x in v),'terminal',sum(bool(x['terminal']) for x in v))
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
archive=O/'h34.zip';tmp.replace(archive)
checksum=sha(archive)
save(O/'h34.zip.sha256',(checksum+'  h34.zip\n').encode())
save(O/'FINISHED',encode(dict(checked=len(rows),sha256=checksum)))
print('COMPLETE',archive,checksum)

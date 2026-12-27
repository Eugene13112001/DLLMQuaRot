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
change('max_new_tokens=16384',"max_new_tokens=branch['limit']")
change('if not intervened: assert tokens==expected','assert branch["edits"]>0')
change('intervened=branch["changed"]>0','intervened=branch["changed"]>0 or branch["edits"]>0')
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
import os,time,math,shutil,random
def write(f,d):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
    tmp.replace(f)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def freeze(f,b):
    if f.exists():assert digest(f)==hashlib.sha256(b).hexdigest(),f
    else:
        tmp=f.with_suffix(f.suffix+'.tmp');tmp.write_bytes(b);tmp.replace(f)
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
def choose(row,r):
    h=row['hidden'];q=row['q'];s=row['probs'];base=row['chosen']
    if not r['rollback']<=row['block']<r['trigger']:return base
    if r['arm']=='A':return q
    if r['arm']=='B':return [row['local']] if 'local' in row else base
    if r['edits'] or len(q)!=1 or len(h)<2 or max(s)>.60:return base
    alt=sorted((k for k in h if k not in base),key=lambda k:(-s[h.index(k)],k))
    return [alt[0] if r['arm']=='C' else random.Random(r['seed']).choice(alt)]
def assertpass(x,t):
    b=x['block']
    for k in x['chosen']:
        i=b+k
        if i<len(t):assert i>=0 and t[i]==x['tokens'][x['hidden'].index(k)],i
def update(row,r):
    j=r['passes']
    baseline=row['chosen']
    chosen=choose(row,r)
    if not r['edits']:
        ref=r['ref'][j-1]
        assert all(ref[k]==row[k] for k in ['block','step','q','chosen','hidden']),(j,'selection drift')
        assertpass(row,r['original'])
        if chosen!=baseline:
            assert j==r['expected_first'] and chosen==r['expected_choice'],(j,'decision drift')
            r['first']=j
    if chosen!=baseline:r['edits']+=1
    row['h17']=baseline
    row['chosen']=chosen
    r['changed']+=int(chosen!=row['q'])
    if row['block']<r['rollback']:
        r['prefix_passes']+=1;r['prefix_checks']+=int('local' in row)
    return chosen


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

        row.update(local=h[j],local_tokens=u[0,h].tolist(),local_probs=pp,margin=margin)
    row['chosen']=ch
    ch=update(row,run)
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
H=O.parent/'dream_h17_recent32_margin01_24576_v1'
S=O/'source';S.mkdir(exist_ok=True)
cases=p.read(O/'cases.json')
assert len(cases)==15 and sum('qumix' in f for f in cases)==7
arms=['A','B','C','Random']
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
policy=p.read(p.KV/'policy.json')
cal=digest(p.QM/'calibration_k4v4.pt')
assert policy['v_bits']==4
sig={str(f):digest(f) for f in [Path(__file__),Path(p.__file__),p.QM/'quant_runner_k4v4.py',Path(p.kv.__file__),p.KV/'policy.json',R/'replay90.py',O/'cases.json']}
sig.update(cal=cal,model=str(p.MODEL),revision=str(p.REV))
freeze(O/'protocol.json',json.dumps(sig,sort_keys=True).encode())
freeze(O/'replay29.py',src.encode())
for file in [Path(p.__file__),R/'replay90.py',H/'extend17.py',p.KV/'policy.json']:
    freeze(S/file.name,file.read_bytes())
def lines(path):
    with gzip.open(path,'rt') as fp:
        for line in fp:yield json.loads(line)
def analyze(f,hashes):
    g=f.with_suffix('.jsonl.gz')
    for path,sha in zip((f,g),hashes):
        assert digest(path)==sha,path
        freeze(S/path.name,path.read_bytes())
    d=p.read(f);i=d['id'];m=d['mode'];t=d['token_ids']
    assert len(t)==d['budget']==24576 and terminal(t) and not d['correct']
    k=p.read(p.KV/f'kvq_{i}.json');q=p.read(p.QM/f'qumix_{i}.json')
    prompt=k['meta']['prompt'];item=q if m.startswith('qumix') else k
    assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
    assert k['meta']['policy_hash']==digest(p.KV/'policy.json')
    assert d['gold']==q['accepted_answers']
    onset,end,period=detect(t)
    first=next(lines(g))['block']
    def floor(x):return first+32*((x-first)//32)
    trigger=min(24576,floor(end-1)+32)
    rollback=max(0,floor(onset)-64)
    assert 0<rollback<end<=trigger<24576
    limit=24576-trigger+rollback
    assert limit%32==0 and limit>=rollback
    base=dict(id=i,mode=m,source=f.name,onset=onset,detected=end,period=period,trigger=trigger,
        rollback=rollback,discarded=trigger-rollback,limit=limit,old_correct=int(d['correct']),
        old_pred=d['pred'],seed=f'H29-v1:{i}:{m}',discarded_passes=0,discarded_checks=0)
    plans=[dict(base,arm=a,edits=0,expected_first=0,expected_choice=[]) for a in arms]
    for j,x in enumerate(lines(g),1):
        if x['block']>=trigger:break
        assertpass(x,t)
        for r in plans:
            if x['block']>=rollback:
                r['discarded_passes']+=1
                r['discarded_checks']+=int('local' in x)
            if not r['expected_first']:
                ch=choose(x,r)
                if ch!=x['chosen']:
                    r.update(expected_first=j,expected_choice=ch)
    assert plans[2]['expected_first']==plans[3]['expected_first']
    return plans,item,prompt
jobs=[];rows=[]
for name,hashes in cases.items():
    plan,item,prompt=analyze(H/name,hashes)
    print(name,'detect',plan[0]['detected'],'rollback',plan[0]['rollback'],'first edits',[x['expected_first'] for x in plan],flush=True)
    jobs.extend((x,item,prompt) for x in plan)
freeze(O/'plan.json',json.dumps([r for r,_,_ in jobs],sort_keys=True,indent=2).encode())
def paths(r):
    dest=O/(Path(r['source']).stem+'_'+r['arm']+'.json')
    return dest,dest.with_suffix('.jsonl.gz')
def report():
    if rows:
        with (O/'tmp.csv').open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in rows))))
            w.writeheader();w.writerows(rows)
        (O/'tmp.csv').replace(O/'per_id.csv')
    txt=[f'Checked {len(rows)}/60 | remaining {60-len(rows)} | shared budget 24576']
    for m in ['qumix_k4v4','dllm_kvq_k4v4']:
        for a in arms:
            v=[x for x in rows if x['arm']==a and x['mode']==m]
            txt.append(f"{m} {a} n={len(v)} no_edit={sum(x['reused'] for x in v)} terminal={sum(bool(x['terminal']) for x in v)} cap={sum(x['spent']==24576 for x in v)} correct={[x['id'] for x in v if x['correct']]}")
    s='\n'.join(txt)+'\n';(O/'tmp.txt').write_text(s);(O/'tmp.txt').replace(O/'summary.txt')
    print(s,flush=True)
def verify(r):
    f,g=paths(r);d=p.read(f)
    assert all(d[k]==v for k,v in r.items() if k!='edits')
    assert d['trace_sha']==digest(g) and d['protocol']==digest(O/'protocol.json')
    t=d['token_ids']
    assert d['spent']==len(t)+r['discarded']<=24576
    assert d['correct']==(d['pred'] in d['gold'])
    assert d['terminal']==terminal(t)
    assert bool(d['edits'])==bool(r['expected_first'])
    assert t[:r['rollback']]==p.read(S/r['source'])['token_ids'][:r['rollback']]
    assert sum(1 for _ in lines(g))==d['passes']
    rows.append({k:v for k,v in d.items() if k not in ('token_ids','text','gold','prompt')})
def execute(r,item,prompt):
    f,g=paths(r);orig=p.read(S/r['source']);t=orig['token_ids']
    tr=(S/r['source']).with_suffix('.jsonl.gz')
    run=dict(r,name='h29',start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={},
        original=t,ref=[],first=0,prefix_checks=0,prefix_passes=0)
    reuse=not r['expected_first']
    part=O/(g.name+f'.{time.time_ns()}.part')
    now=time.monotonic()
    with gzip.open(part,'wt',compresslevel=2) as fp:
        if reuse:
            out=t[:r['limit']]
            for x in lines(tr):
                if x['block']>=len(out):break
                assertpass(x,out)
                run['passes']+=1;run['checks']+=int('local' in x)
                run['proposed']+=int('local' in x and x['local']!=x['q'][0])
                run['changed']+=int(x['chosen']!=x['q'])
                x['h17']=x['chosen']
                fp.write(json.dumps(x,separators=(',',':'))+'\n')
            nfe=None
        else:
            from itertools import islice
            run['ref']=list(islice(lines(tr),r['expected_first']))
            run['trace']=fp
            c=dict(id=r['id'],mode=r['mode'],gold=orig['gold'],query_offsets=[])
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            _,_,res=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
            torch.cuda.synchronize()
            out=run['tokens'];nfe=res['nfe']
            assert run['first']==r['expected_first'] and run['edits']>0
    assert len(out)<=r['limit'] and out[:r['rollback']]==t[:r['rollback']]
    text=tok.decode(out,skip_special_tokens=True)
    after=item['after_think'] if r['mode'].startswith('qumix') else item['meta']['after_think']
    pred=p.answer(text,after)
    if not reuse:assert pred==res['pred']
    diff=next((i for i,(a,b) in enumerate(zip(t,out)) if a!=b),None)
    if g.exists():g.rename(O/(g.name+f'.{time.time_ns()}.orphan'))
    part.replace(g)
    d=dict(r)
    d.update({k:run[k] for k in ('passes','checks','changed','proposed','edits','prefix_passes','prefix_checks')})
    d.update(text=text,token_ids=out,prompt=prompt,gold=orig['gold'],pred=pred,correct=pred in orig['gold'],
        terminal=terminal(out),length=len(out),spent=len(out)+r['discarded'],first_token_difference=diff,
        trace_sha=digest(g),protocol=digest(O/'protocol.json'),reused=reuse,replay_nfe=nfe,
        seconds=time.monotonic()-now,uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
        peak_bytes=None if reuse else torch.cuda.max_memory_allocated(),
        logical_passes=run['passes']+r['discarded_passes'],logical_checks=run['checks']+r['discarded_checks'])
    write(f,d);verify(r)
pending=[]
for r,item,prompt in jobs:
    if paths(r)[0].exists():verify(r)
    elif not r['expected_first']:execute(r,item,prompt)
    else:pending.append((r,item,prompt))
report()
if pending and sys.argv[4]=='check':
    print('H29 CPU OK | need GPU',len(pending));sys.exit()
if pending:
    assert sys.argv[4]=='run' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,sha=p.load_qumix()
    assert sha==cal and not getattr(model.config,'use_sliding_window',False)
    write(O/f'runtime_{time.time_ns()}.json',dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),uuid=os.environ['CUDA_VISIBLE_DEVICES']))
    for r,item,prompt in pending:
        if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
        print('Starting',r['id'],r['mode'],r['arm'],flush=True)
        execute(r,item,prompt);report()
assert len(rows)==60
def files():
    return sorted(f for f in O.rglob('*') if f.is_file() and f.suffix in ('.json','.gz','.py','.sh','.txt','.csv','.log') and not f.name.startswith('queue_'))
fs=files()
tmp=O/'archive.tmp'
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    sums={}
    for f in fs:
        b=f.read_bytes();name=str(f.relative_to(O))
        z.writestr(name,b,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
        sums[name]=hashlib.sha256(b).hexdigest()
    z.writestr('manifest.json',json.dumps(sums,indent=2))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
archive=O/'h29.zip';tmp.replace(archive)
checksum=digest(archive)
(O/'h29.zip.sha256').write_text(checksum+'  h29.zip\n')
write(O/'FINISHED',dict(checked=len(rows),sha256=checksum))
print('COMPLETE',archive,checksum)

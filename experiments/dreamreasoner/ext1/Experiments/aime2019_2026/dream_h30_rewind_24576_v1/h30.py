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
def assertpass(x,t):
    b=x['block']
    for k in x['chosen']:
        i=b+k
        if i<len(t):assert i>=0 and t[i]==x['tokens'][x['hidden'].index(k)],i
def update(row,r):
    j=r['passes']
    baseline=row['chosen']
    chosen=choose(row,r,r['original'])
    if not r['edits']:
        ref=r['ref'][j-1]
        assert all(ref[k]==row[k] for k in ['block','step','q','chosen','hidden']),(j,'selection drift')
        assertpass(row,r['original'])
        if chosen!=baseline:
            assert j==r['expected_first'] and chosen==r['expected_choice'],(j,'decision drift')
            assert ref['tokens']==row['tokens'] and ref['probs']==row['probs'],(j,'candidate drift')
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
strategies=['Random','Late','Distant','SameToken']
arms=[a+str(k) for k in range(3) for a in strategies]
previous=O.parent/'dream_h29_rewind_24576_v1'/'h29.zip'
sha29=digest(previous)
assert sha29=='98cce761ec34549cff336f2a6aa4e492cfaad71dd0784cb15a9b876634f5a5db'
Z=zipfile.ZipFile(previous)
assert Z.testzip() is None
freeze(S/'h29.zip',previous.read_bytes())
conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
policy=p.read(p.KV/'policy.json')
cal=digest(p.QM/'calibration_k4v4.pt')
assert policy['v_bits']==4
sig={str(f):digest(f) for f in [Path(__file__),Path(p.__file__),p.QM/'quant_runner_k4v4.py',Path(p.kv.__file__),p.KV/'policy.json',R/'replay90.py',O/'cases.json']}
sig.update(h29=sha29,cal=cal,model=str(p.MODEL),revision=str(p.REV))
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
        old_pred=d['pred'],discarded_passes=0,discarded_checks=0)
    plans=[dict(base,arm=a,strategy=a[:-1],rep=int(a[-1]),seed=(f'H29-v1:{i}:{m}' if a[-1]=='0' else f'H30-v1:{i}:{m}:{a[-1]}'),edits=0,expected_first=0,expected_choice=[]) for a in arms]
    for j,x in enumerate(lines(g),1):
        if x['block']>=trigger:break
        assertpass(x,t)
        for r in plans:
            if x['block']>=rollback:
                r['discarded_passes']+=1
                r['discarded_checks']+=int('local' in x)
            if not r['expected_first']:
                ch=choose(x,r,t)
                if ch!=x['chosen']:
                    v=ch[0];b=x['block'];h=x['hidden'];k=h.index(v)
                    r.update(expected_first=j,expected_choice=ch,position=b+v,original_position=b+x['chosen'][0],
                        hidden_count=len(h),distance=abs(v-x['chosen'][0]),confidence=x['probs'][k],
                        rank=1+sum(y>x['probs'][k] for y in x['probs']),candidate=x['tokens'][k],
                        previous_token=t[b+v],same_token=x['tokens'][k]==t[b+v])
    assert plans[0]['expected_first']==plans[4]['expected_first']==plans[8]['expected_first']>0
    known={}
    for r in plans:
        key=(r['expected_first'],tuple(r['expected_choice']))
        r['copy_from']=known.get(key,'')
        known.setdefault(key,r['arm'])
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
    txt=[f'Checked {len(rows)}/180 | remaining {180-len(rows)} | shared budget 24576']
    for m in ['qumix_k4v4','dllm_kvq_k4v4']:
        for a in arms:
            v=[x for x in rows if x['arm']==a and x['mode']==m]
            txt.append(f"{m} {a} n={len(v)} no_edit={sum(not x['edits'] for x in v)} terminal={sum(bool(x['terminal']) for x in v)} cap={sum(x['spent']==24576 for x in v)} correct={[x['id'] for x in v if x['correct']]}")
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
    assert d['edits']==int(bool(r['expected_first']))
    if d['edits']:
        assert d['position']<len(t) and t[d['position']]==r['candidate']
        if r['strategy']=='SameToken':assert r['same_token']
        if r['strategy']=='Distant':assert r['distance']>=8
        if r['strategy']=='Late':assert 2<=r['hidden_count']<=8
    assert t[:r['rollback']]==p.read(S/r['source'])['token_ids'][:r['rollback']]
    edits=[];n=0
    for n,x in enumerate(lines(g),1):
        assertpass(x,t)
        if x['chosen']!=x['h17']:edits.append((n,x['chosen']))
    assert n==d['passes']
    assert edits==([(r['expected_first'],r['expected_choice'])] if r['expected_first'] else [])
    rows.append({k:v for k,v in d.items() if k not in ('token_ids','text','gold','prompt')})
def reuse_result(r):
    f,g=paths(r)
    if r['arm']=='Random0':
        name=Path(r['source']).stem+'_Random.json'
        d=json.loads(Z.read(name));data=Z.read(name[:-5]+'.jsonl.gz')
        assert d['seed']==r['seed']
        via='H29'
    else:
        a,b=paths(dict(r,arm=r['copy_from']))
        if not a.exists():return False
        d=p.read(a);data=b.read_bytes();via=a.name
        assert d.get('via')!='pending'
    assert all(d[k]==r[k] for k in ('id','mode','rollback','trigger','limit','expected_first','expected_choice'))
    assert hashlib.sha256(data).hexdigest()==d['trace_sha']
    freeze(g,data)
    d.update({k:v for k,v in r.items() if k!='edits'})
    d.update(protocol=digest(O/'protocol.json'),via=via,reused=True,seconds=0,peak_bytes=None,uuid=None)
    write(f,d);verify(r)
    return True
def execute(r,item,prompt):
    f,g=paths(r);orig=p.read(S/r['source']);t=orig['token_ids']
    tr=(S/r['source']).with_suffix('.jsonl.gz')
    run=dict(r,name='h30',start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={},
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
    d.update(via='no_edit' if reuse else 'GPU',text=text,token_ids=out,prompt=prompt,gold=orig['gold'],pred=pred,correct=pred in orig['gold'],
        terminal=terminal(out),length=len(out),spent=len(out)+r['discarded'],first_token_difference=diff,
        trace_sha=digest(g),protocol=digest(O/'protocol.json'),reused=reuse,replay_nfe=nfe,
        seconds=time.monotonic()-now,uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
        peak_bytes=None if reuse else torch.cuda.max_memory_allocated(),
        logical_passes=run['passes']+r['discarded_passes'],logical_checks=run['checks']+r['discarded_checks'])
    write(f,d);verify(r)
pending=[]
for r,item,prompt in jobs:
    if paths(r)[0].exists():verify(r)
    elif r['arm']=='Random0' or r['copy_from']:
        if not reuse_result(r):pending.append((r,item,prompt))
    elif not r['expected_first']:execute(r,item,prompt)
    else:pending.append((r,item,prompt))
report()
if pending and sys.argv[4]=='check':
    print('H30 CPU OK | actual GPU generations',sum(not r['copy_from'] for r,_,_ in pending),'| copies pending',sum(bool(r['copy_from']) for r,_,_ in pending));sys.exit()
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
        if r['copy_from']:assert reuse_result(r)
        else:execute(r,item,prompt)
        report()
assert len(rows)==180
with (O/'per_case.csv').open('w',newline='') as stream:
    writer=csv.writer(stream)
    writer.writerow(['source','strategy','edits','distinct_edits','correct_of_3','no_terminal_of_3','answers'])
    for name in cases:
        for a in strategies:
            v=sorted([x for x in rows if x['source']==name and x['strategy']==a],key=lambda x:x['rep'])
            assert [x['rep'] for x in v]==[0,1,2]
            writer.writerow([name,a,sum(x['edits'] for x in v),len({(x['expected_first'],x['position']) for x in v if x['edits']}),sum(x['correct'] for x in v),sum(not x['terminal'] for x in v),[x['pred'] for x in v]])
def files():
    return sorted(f for f in O.rglob('*') if f.is_file() and f.suffix in ('.json','.gz','.py','.sh','.txt','.csv','.log','.zip') and f.name!='h30.zip' and not f.name.startswith('queue_'))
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
archive=O/'h30.zip';tmp.replace(archive)
checksum=digest(archive)
(O/'h30.zip.sha256').write_text(checksum+'  h30.zip\n')
write(O/'FINISHED',dict(checked=len(rows),sha256=checksum))
print('COMPLETE',archive,checksum)

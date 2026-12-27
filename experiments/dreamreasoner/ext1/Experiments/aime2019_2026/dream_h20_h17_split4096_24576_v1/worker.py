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
    before=len(run['tokens_by_pos'])
    active=(before<4096)==(run['name']=='early')
    row.update(committed_before=before,active=active,arm=run['name'])
    if active and b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02:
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
    row['committed']=[t[h.index(j)] for j in ch]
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
H=O.parent/'dream_h17_recent32_margin01_24576_v1'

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
longids={63,64,70,73,74,76,77,78,80,81,82,85,88,2009,2011,2012,2013,2014,2015,2016,2017,2018,2019,2022,2024,2027,2030,2032,2033,2034,2043,2044,2045,2046,2048,2049,2051,2052,2057,2058,2059,2060,2061,2062,2063,2064}
assert len(longids)==46 and longids<=set(ids)
assert (H/'FINISHED').exists()
archive=O.parent/'h20_offline_20261219_091652_xaPF.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='efc451f89468d987e6bbc9b0c70b890277ad0a10dd5fe8383a5be59b0f70fe77',archive
with zipfile.ZipFile(archive) as az:
    plan=az.read('plan.csv')
(O/'plan.csv').write_bytes(plan)
schedule={(int(v['id']),v['mode'],v['arm']):v for v in csv.DictReader(plan.decode('utf-8-sig').splitlines())}
assert len(schedule)==332 and sum(x['action']=='run' for x in schedule.values())==164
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
        ref=H/f'{i}_{m}.json'
        full=p.read(ref)
        ht=ref.with_suffix('.jsonl.gz')
        ct=f.with_suffix('.jsonl.gz')
        assert (full['id'],full['mode'],full['budget'])==(i,m,24576)
        assert full['correct']==(full['pred'] in c['gold']) and full['gold']==c['gold']
        assert full['trace_sha']==p.digest(ht.read_bytes()),ht
        assert full['control_16k']==ctrl['correct'] and full['control_file_16k']==str(f)
        assert full['control']==int(ctrl['correct'] or i in ({2038,2048,2061} if m==modes[0] else {2024}))
        assert full['length']==len(full['token_ids'])<=24576
        ck=p.digest(ct.read_bytes())
        key=p.digest(key.encode()+ref.read_bytes()+ck.encode())
        for arm in ('early','late'):
            dest=O/f'{i}_{m}_{arm}.json'
            tr=dest.with_suffix('.jsonl.gz')
            base=dict(id=i,mode=m,arm=arm,budget=24576,split=4096,group='long' if i in longids else 'short',
                control=int(full['control']),bf16=int(full['bf16']),h17=int(full['correct']),
                h17_length=full['length'],h17_pred=full['pred'],h17_changed=full['changed'],
                h17_checks=full['checks'],h17_nfe=full['nfe'],control_source=str(f),
                reference_trace=str(ht if arm=='early' else ct),reference_file=str(ref if arm=='early' else f),
                reference_sha=full['trace_sha'] if arm=='early' else ck,file=str(dest),trace=str(tr))
            entry=schedule[i,m,arm]
            assert entry['action'] in ('run','reuse')
            base['origin']='gpu'
            if entry['action']=='reuse':
                assert entry['reason']==('no_late_swaps' if arm=='early' else 'no_late_opportunity')
                assert (O.parent/entry['reference']).resolve()==Path(base['reference_file']).resolve()
                base['origin']='derived_h17' if arm=='early' else 'derived_control'
            jobs.append((c,item,prompt,key+arm,dest,tr,base))
assert len(jobs)==332
for m,expected in zip(modes,[(47,50),(44,49)]):
    g=[x[-1] for x in jobs if x[-1]['mode']==m and x[-1]['arm']=='early']
    assert (sum(x['control'] for x in g),sum(x['h17'] for x in g))==expected
write(O/'protocol.json',dict(ids=ids,long_bf16_ids=sorted(longids),modes=modes,revision=p.REV,
    gate='early if committed generated positions before pass <4096, late otherwise; exclude prompt',
    budget=24576,signature=sig,threshold=.9,top=.60,gap=.02,margin=.01,window=32,
    scoring='Control24 and BF16 from completed 24K H17 paired table. Grouping by BF16 length is descriptive.'))
def validate_trace(part,base,run):
    n=checks=swaps=steps=prefix=late_steps=0
    early=base['arm']=='early'
    with gzip.open(part,'rt') as h,gzip.open(base['reference_trace'],'rt') as ref:
        for line in h:
            x=json.loads(line)
            steps+=1
            ch=x['chosen']
            assert x['committed_before']==n and x['active']==((n<4096)==early)
            assert len(ch)==len(x['q'])
            if not x['active']:assert 'local' not in x and ch==x['q']
            if 'local' in x:checks+=1
            if ch!=x['q']:swaps+=1
            if n<4096:
                y=json.loads(next(ref))
                if early:
                    b,s,q,hid,t,k=(y[j] for j in ('block','step','q','hidden','tokens','chosen'))
                else:
                    b,s,q,_,k,hid,t=y[:7]
                assert (b,s,q,k)==(x['block'],x['step'],x['q'],ch),(base['file'],steps,'order')
                assert [t[hid.index(j)] for j in k]==x['committed'],(base['file'],steps,'tokens')
                prefix+=1
            else:late_steps+=1
            n+=len(ch)
    assert (steps,checks,swaps,n)==(run['passes'],run['checks'],run['changed'],len(run['tokens_by_pos']))
    if late_steps==0:
        assert run['tokens']==p.read(Path(base['reference_file']))['token_ids']
    return dict(prefix_passes=prefix,late_passes=late_steps,committed_positions=n)
def derive(job):
    c,item,prompt,key,dest,tr,base=job
    early=base['arm']=='early'
    ref=p.read(Path(base['reference_file']))
    if not early:assert ref['length']<16384 and ref['correct']==base['control']
    tmp=tr.with_suffix('.derived')
    states={}
    checks=proposed=changed=0
    with gzip.open(base['reference_trace'],'rt') as h,gzip.open(tmp,'wt',compresslevel=2) as g:
        for step,line in enumerate(h,1):
            y=json.loads(line)
            if early:
                x=y
            else:
                b,s,q,_,k,hid,t,pr=y[:8]
                x=dict(block=b,step=s,q=q,chosen=k,hidden=hid,tokens=t,probs=pr)
            n=len(states)
            active=(n<4096)==early
            q=x['q'];ch=x['chosen'];pr=x['probs'];hid=x['hidden']
            gate=x['block']>=32 and len(q)==1 and len(hid)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02
            if not active:
                assert q==ch,dest
                for field in ('local','local_tokens','local_probs','margin'):x.pop(field,None)
            else:
                assert gate==('local' in x),dest
                if gate:
                    checks+=1
                    proposed+=int([x['local']]!=q)
                    assert ch==([x['local']] if x['margin']>=.01 else q)
                else:assert ch==q
            changed+=int(q!=ch)
            committed=[x['tokens'][hid.index(j)] for j in ch]
            x.update(committed_before=n,active=active,arm=base['arm'],committed=committed,derived=True)
            for j,tokid in zip(ch,committed):
                pos=x['block']+j
                assert pos>=0 and pos not in states
                states[pos]=tokid
            g.write(json.dumps(x,separators=(',',':'))+'\n')
    assert all(states.get(j)==token for j,token in enumerate(ref['token_ids']))
    audit=validate_trace(tmp,base,dict(passes=step,checks=checks,changed=changed,tokens_by_pos=states,tokens=ref['token_ids']))
    tmp.replace(tr)
    z=dict(base,**audit)
    z.update({k:ref[k] for k in ('pred','correct','token_ids','text','nfe','length')})
    z.update(key=key,gold=c['gold'],cycle=cycle(ref['token_ids']),trace_sha=p.digest(tr.read_bytes()),
             prompt=prompt,revision=p.REV,signature=sig,checks=checks,proposed=proposed,changed=changed,
             passes=step,seconds=None,peak_bytes=None,gpu=None)
    write(dest,z)

def verified(job):
    c,item,prompt,key,dest,tr,base=job
    d=p.read(dest)
    assert d['key']==key and d['trace_sha']==p.digest(tr.read_bytes()),dest
    assert d['correct']==(d['pred'] in c['gold']) and len(d['token_ids'])==d['length']<=24576
    assert d['changed']<=d['proposed']<=d['checks']<=d['passes']
    assert d['prefix_passes']+d['late_passes']==d['passes']
    assert all(d[k]==v for k,v in base.items())
    return {k:v for k,v in d.items() if k not in ('token_ids','text','gold','prompt')}
def table(name,data):
    if not data:return
    tmp=O/(name+'.tmp')
    with tmp.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in data))))
        w.writeheader();w.writerows(data)
    tmp.replace(O/(name+'.csv'))
def report():
    table('per_id',rows)
    pairs=[];tests=[]
    lines=[f'Checked {len(rows)}/332 | H20 | cap 24576 | split 4096']
    lines.append(f'GPU completed {len(rows)-168}/164 | reused 168 | remaining {332-len(rows)}')
    for m in modes:
        by={(x['id'],x['arm']):x for x in rows if x['mode']==m}
        for i in ids:
            if (i,'early') not in by or (i,'late') not in by:continue
            u,v=by[i,'early'],by[i,'late']
            pairs.append(dict(id=i,mode=m,group=u['group'],control=u['control'],h17=u['h17'],
                early=int(u['correct']),late=int(v['correct']),bf16=u['bf16'],
                early_origin=u['origin'],late_origin=v['origin'],early_changed=u['changed'],late_changed=v['changed'],late_reached=int(v['late_passes']>0)))
        for group in ('all','short','long'):
            g=[x for x in pairs if x['mode']==m and (group=='all' or x['group']==group)]
            if not g:continue
            z=[sum(x[k] for x in g) for k in ('control','h17','early','late','bf16')]
            lines.append(f'{m} {group} n={len(g)} K4V4/H17/early/late/BF16={z}')
            for a,b in [('early','late'),('early','control'),('late','control'),('h17','control'),('h17','early'),('h17','late')]:
                w=[x['id'] for x in g if x[a]>x[b]]
                l=[x['id'] for x in g if x[a]<x[b]]
                n=len(w)+len(l)
                pv=min(1.,2*sum(math.comb(n,k) for k in range(min(len(w),len(l))+1))/2**n)
                tests.append(dict(mode=m,group=group,comparison=a+'-'+b,n=len(g),wins=len(w),losses=len(l),
                    delta_pp=100*(len(w)-len(l))/len(g),p_exact_unadjusted=pv,win_ids=w,loss_ids=l))
    table('paired',pairs);table('tests',tests)
    txt='\n'.join(lines)+'\n'
    tmp=O/'summary.tmp';tmp.write_text(txt);tmp.replace(O/'summary.txt')
    print(txt,flush=True)
for job in jobs:
    if not job[4].exists() and job[-1]['origin']!='gpu':
        derive(job)
    if job[4].exists():rows.append(verified(job))
assert sum(x['origin']!='gpu' for x in rows)==168
report()
if sys.argv[4]=='check':
    print('H20 CPU OK | b32 greedy .9 cap24576 | top<=.60 gap<=.02 margin>=.01 | no swap cap')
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
    assert base['origin']=='gpu'
    print('Starting',dest.name,flush=True)
    if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free. Resume later.')
    run=dict(name=base['arm'],start=-1,step=-1,changed=0,proposed=0,checks=0,passes=0,tokens_by_pos={})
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

    try:
        assert len(tokens)<=24576
        audit=validate_trace(part,base,run)
    except Exception:
        bad=O/f'mismatch_{dest.stem}_{time.time_ns()}.json'
        write(bad,dict(token_ids=tokens,meta=base,result=res))
        part.replace(bad.with_suffix('.jsonl.gz'))
        raise
    part.replace(tr)
    cap=dict(base)
    cap.update(res,prompt=prompt,revision=p.REV,signature=sig,**audit)
    cap.update(key=key,gold=c['gold'],token_ids=tokens,text=tok.decode(tokens,skip_special_tokens=True),
        cycle=cycle(tokens),seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),
        trace_sha=p.digest(tr.read_bytes()),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        **{k:run[k] for k in ('changed','proposed','checks','passes')})
    write(dest,cap)
    rows.append(verified(job))
    report()
assert len(rows)==len(jobs)==332
with zipfile.ZipFile(O/'archive.tmp','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    z.write(archive,'offline_audit.zip')
    for f in H.iterdir():
        if f.is_file() and f.suffix in ('.json','.csv','.gz','.txt','.py'):
            z.write(f,'reference_h17/'+f.name)
    for f in O.iterdir():
        if f.suffix in ('.json','.py','.csv','.txt','.gz','.sh','.log'):
            z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(O/'archive.tmp') as z:assert z.testzip() is None
(O/'archive.tmp').replace(O/'h20.zip')
(O/'FINISHED').write_text('332/332\n')
print('COMPLETE',O/'h20.zip')


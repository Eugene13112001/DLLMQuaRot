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
kv=p.kv;decision=p.decision
def record(take,args,check,start,step,n,run):
    if run['recover'] and start-n>=run['plan']['trigger']:raise EndRecovery
    hidden,ids,prob=args[1:4]
    b=start-n
    q=p.ids_where(take)
    h=p.ids_where(hidden)
    assert q and set(q)<=set(h)
    t=ids[0,h].tolist()
    pr=prob[0,h].tolist()
    ch=q
    row=dict(block=b,step=step+1,hidden=h,tokens=t,probs=pr,q=q,chosen=list(q))
    run['passes']+=1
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
                for chunks in obs.raw: chunks.clear()
            elif quant_cache is not None:
                result=native(block,**dict(kw,past_key_values=quant_cache))
                for i,l in enumerate(quant_cache.layers):
                    cache.update(l.keys[:,:,start:],l.values[:,:,start:],i)
            else:
                result=native(block,**kw)
            quant_cache=None
            return result
        step+=1
        if c["mode"]=="bf16":return native(block,**kw)
        if not obs and quant_cache is None and start:
            quant_cache=kv.quantized_cache(model,native,block,kw,policy)
        qkw=dict(kw,past_key_values=quant_cache if quant_cache is not None else cache)
        result=native(block,**qkw)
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

import io,traceback
from itertools import islice
from collections import Counter
sys.path.insert(0,str(O))
import offline37 as off
F=B/'h37_cpu_20261222_095845_LgoFHk'
for f in [F/'all.csv',F/'report.txt',F/'audit.py',O/'offline37.py',O/'queue37.sh',O/'h37.py',O/'judge.py']:
    copy(f)
assert 'COMPLETE' in (F/'report.txt').read_text()
assert (F/'audit.py').read_text().strip()==(O/'offline37.py').read_text().strip()
rows=off.records(F/'all.csv')
assert len(rows)==len(set(x['key'] for x in rows))==359
assert Counter(x['action'] for x in rows)==dict(no_alarm=318,replay=37,recover_pass=4)
assert sum(int(x['matched_h17']) for x in rows if not int(x['pilot']))==339
jobs=[];inputs={};done={}
def norm(x):
    if isinstance(x,list):
        b,s,q,_,ch,h,t,p0=x[:8]
        return dict(block=b,step=s,q=q,chosen=ch,hidden=h,tokens=t,probs=p0)
    return x
def update(row,r):
    n=r['passes'];base=row['q'];plan=r['plan']
    if r['recover'] or n<=plan['first']:
        if n<=len(r['ref']):
            x=r['ref'][n-1]
            assert all(row[k]==x[k] for k in ['block','hidden','q']),(n,'order drift',row['block'])
        for v in base:
            pos=row['block']+v
            if pos<len(r['original']):
                assert pos>=0 and row['tokens'][row['hidden'].index(v)]==r['original'][pos],(n,pos,'token drift')
    if not r['recover'] and n==plan['first']:
        x=r['ref'][n-1]
        assert row['tokens']==x['tokens'] and row['probs']==x['probs'],(n,'candidate drift')
        assert len(base)==1 and row['block']+base[0]==plan['old_position']
        pick=plan['position']-row['block']
        assert pick!=base[0] and pick in row['hidden'] and row['tokens'][row['hidden'].index(pick)]==plan['candidate']
        row['chosen']=[pick];r['edits']+=1;r['changed']+=1
    return row['chosen']
plan=read(U/'plan.json')
for x in rows:
    assert x['mode'] in off.modes and x['ds'] in ('aime','omni')
    key=x['key'];m=x['mode'];i=int(x['id'])
    assert key==f"{x['ds']}_{i}_{m}"
    f=B/x['file'];g=trace(f)
    assert sha(f)==x['json_sha'] and sha(g)==x['trace_sha'],key
    src=read(f);t=src['token_ids']
    if x['extension']:
        ext=B/x['extension'];assert sha(ext)==x['extension_sha']
        u=read(ext)['token_ids'];assert u[:len(t)]==t;t=u
    assert len(t)==int(x['length'])<=24576
    if x['action']=='no_alarm':continue
    for z in [f,g]+([ext] if x['extension'] else []):copy(z,key+'_'+z.name)
    r,state=off.analyze(t,len(src['token_ids']),g.read_bytes(),src)
    for k in ('action','trigger','rollback','discarded','limit','first','position','old_position','state_sha'):
        assert str(r.get(k) if r.get(k)!=None else '')==x.get(k,''),(key,k)
    if x['ds']=='omni':
        z=plan[str(i)];prompt=z['prompt'];gold=z['gold'];after=None
    else:
        k=read(p.KV/f'kvq_{i}.json');q=read(p.QM/f'qumix_{i}.json')
        prompt=k['meta']['prompt'];gold=q['accepted_answers']
        after=q['after_think'] if m.startswith('qumix') else k['meta']['after_think']
        assert q['calibration_sha256']==cal and q['prompt_sha256']==p.digest(prompt.encode())
        assert k['meta']['policy_hash']==sha(p.KV/'policy.json')
    r.update(key=key,ds=x['ds'],mode=m,id=i,source_sha=x['json_sha'],prompt_sha=p.digest(prompt.encode()),gold=gold,after_think=after)
    inputs[key]=(t,g,prompt,gold,after)
    jobs.append(r)
jobs.sort(key=lambda r:(r['action']=='recover_pass',r['ds']!='omni',r['key']))
freeze(O/'plan.json',encode(jobs))
def assess(r,out):
    t,g,prompt,gold,after=inputs[r['key']]
    text=tok.decode(out,skip_special_tokens=True);raw=tok.decode(out,skip_special_tokens=False)
    if r['ds']=='omni':pred,y,status=grade(prompt,raw,gold)
    else:
        pred=p.answer(text,after);y=int(pred in gold);status='aime'
    return dict(correct=y,pred=pred,grade_status=status,raw_text=raw,text=text)
def verify(r):
    f=O/(r['key']+'.json');g=trace(f)
    if not f.exists():return False
    d=read(f);out=d['token_ids'];t=inputs[r['key']][0]
    assert d['protocol']==sig and d['key']==r['key'] and d['source_sha']==r['source_sha']
    assert sha(g)==d['trace_sha'] and len(out)==d['length']<=r['limit']
    assert d['spent']==len(out)+r['discarded']<=24576 and out[:r['rollback']]==t[:r['rollback']]
    assert d['terminal']==off.terminal(out)
    seen={};edits=0
    for j,x in enumerate(lines(g),1):
        if x['chosen']!=x['q']:
            edits+=1
            assert j==d['first'] and x['chosen']==[d['position']-x['block']] and x['q']==[d['old_position']-x['block']]
        for v in x['chosen']:
            pos=x['block']+v
            if pos<len(out):
                assert 0<=pos and pos not in seen and x['tokens'][x['hidden'].index(v)]==out[pos]
                seen[pos]=1
    assert j==d['passes'] and len(seen)==len(out) and edits==d['edits']==int(bool(d['first']))
    done[r['key']]=d
    return True
def report():
    table=[]
    for x in rows:
        d=done.get(x['key']);reuse=x['action']=='no_alarm'
        y=off.grade(x['correct'])
        table.append(dict(x,before=y,after=d['correct'] if d else y if reuse else None,
            via='native' if reuse else 'gpu' if d else 'pending',new_length=d['length'] if d else x['length'] if reuse else '',
            new_terminal=d['terminal'] if d else x['terminal'] if reuse else '',new_grade=d['grade_status'] if d else x['grade_status'] if reuse else '',
            new_file=x['key']+'.json' if d else '',new_trace_sha=d['trace_sha'] if d else '',
            **{('run_'+k):d.get(k) if d else None for k in ['edits','position','old_position','first','distance','fallback','spent','peak_bytes','seconds','nfe','pred','first_diff']}))
    h=io.StringIO();w=csv.DictWriter(h,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    save(O/'per_id.csv',h.getvalue().encode('utf-8-sig'))
    msg=[f'Checked {len(done)}/41 | remaining {41-len(done)} | native reuse 318 | cap 24576 incl discarded']
    for label in ('matched','all'):
        for ds in ('aime','omni'):
            for m in off.modes:
                a=[x for x in table if x['ds']==ds and x['mode']==m and (label=='all' or x['matched_h17']=='1' and x['pilot']=='0')]
                v=[x for x in a if x['after']!=None and x['before']!=None]
                fix=[x['id'] for x in v if x['after']>x['before']]
                loss=[x['id'] for x in v if x['after']<x['before']]
                msg.append(f"{label} {ds} {m} graded={len(v)}/{len(a)} correct={sum(x['before'] for x in v)}->{sum(x['after'] for x in v)} fixed={fix} spoiled={loss}")
    msg.append('Only completed pairs. Pilot 62 excluded from matched. Automatic grading, check manual cases.')
    text='\n'.join(msg)+'\n';save(O/'summary.txt',text.encode());print(text)
def launch(r,g,recover):
    t,src,prompt,gold,after=inputs[r['key']]
    ref=[norm(x) for x in islice(lines(src),r['passes'] if recover else r['first'] or 0)]
    run=dict(name='native',changed=0,passes=0,tokens_by_pos={},edits=0,original=t,ref=ref,plan=r,
             limit=24576 if recover else r['limit'],recover=recover)
    tmp=g.with_name(g.name+'.'+str(time.time_ns())+'.part')
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    with gzip.open(tmp,'wt',compresslevel=2) as fp:
        run['trace']=fp
        try:
            res=replay(model,tok,gen,dict(mode=r['mode'],query_offsets=[]),policy['policy'],qm,params,prompt,branch=run)
        except EndRecovery:
            assert recover
            res=dict(token_ids=t[:r['trigger']],nfe=run['passes'])
    torch.cuda.synchronize()
    out=res['token_ids']
    if recover:
        assert out[:r['trigger']]==t[:r['trigger']] and all(run['tokens_by_pos'].get(j)==t[j] for j in range(r['trigger']))
    else:
        assert run['edits']==int(bool(r['first'])) and len(out)<=r['limit'] and out[:r['rollback']]==t[:r['rollback']]
    res.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),passes=run['passes'],
               edits=run['edits'],trace_sha=sha(tmp),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    if g.exists():g.rename(g.with_name(g.name+'.'+str(time.time_ns())+'.orphan'))
    tmp.replace(g)
    return res
class EndRecovery(Exception):pass
def execute(job):
    r=dict(job);key=r['key'];t,src,prompt,gold,after=inputs[key]
    if r['action']=='recover_pass':
        f=O/(key+'_recovery.json');g=trace(f)
        if not f.exists():
            print('Recovering native passes',key)
            rec=launch(r,g,True)
            save(f,encode(dict(rec,protocol=sig,key=key)))
        rec=read(f);assert rec['protocol']==sig and rec['trace_sha']==sha(g)
        u,_=off.analyze(t[:r['trigger']],r['trigger'],g.read_bytes(),rec)
        for k in ('trigger','onset','detected','period','rollback','discarded','limit'):assert u[k]==r[k],k
        assert u['action'] in ('replay','no_candidate')
        r.update({k:v for k,v in u.items() if k not in ('length','terminal','trace_tokens')})
        inputs[key]=(t,g,prompt,gold,after)
        freeze(O/(key+'_recovered_plan.json'),encode(r))
    f=O/(key+'.json');g=trace(f)
    res=launch(r,g,False);out=res['token_ids']
    cut=t[:r['limit']]
    if not res['edits']:assert out==cut
    d=dict(r);d.update(res);d.update(assess(r,out))
    d.update(protocol=sig,original_action=job['action'],prompt=prompt,spent=len(out)+r['discarded'],
             terminal=off.terminal(out),cut_terminal=off.terminal(cut),same_cut=out==cut,
             first_diff=next((i for i,(a,b) in enumerate(zip(t,out)) if a!=b),None if len(t)==len(out) else min(len(t),len(out))))
    assert d['spent']<=24576
    save(f,encode(d));assert verify(job)
pending=[r for r in jobs if not verify(r)]
report()
if pending and sys.argv[4]=='check':
    print('H37 CPU OK, pending',len(pending));sys.exit()
if pending:
    assert sys.argv[4]=='run' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    idx=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=index','--format=csv,noheader,nounits'],text=True,timeout=30).strip()
    assert idx in list('0123456') and torch.cuda.device_count()==1
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,ck=p.load_qumix()
    assert ck==cal and not getattr(model.config,'use_sliding_window',False)
    for r in pending:
        if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
        print('Starting',r['key'],r['action'],flush=True)
        try:execute(r)
        except AssertionError:
            save(O/(r['key']+'.error.txt'),traceback.format_exc().encode());traceback.print_exc();continue
        report()
assert len(done)==len(jobs)==41,'Incomplete, see *.error.txt'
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
archive=O/'h37.zip';tmp.replace(archive)
checksum=sha(archive)
save(O/'h37.zip.sha256',(checksum+'  h37.zip\n').encode())
save(O/'FINISHED',encode(dict(checked=len(rows),jobs=len(jobs),sha256=checksum)))
print('COMPLETE',archive,checksum)

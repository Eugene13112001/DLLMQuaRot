import sys,os,math,csv,json,hashlib,time,gzip,zipfile,shutil,importlib,subprocess as sp,fcntl,re,io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
O=Path(__file__).resolve().parent
B=O.parent
A=B/'dream_attention_commit_0db22f27bf38'
T=B/'h21_offline_20261220_074857_EPE5bK'
U=B/'omni_math_cpu_v1/run_20261220_082447_ksOEgB'
V=U/'venv/bin/python'
L=Path.home()/'.cache/dream_aime/gpu_locks'
Q=O/'claims'
M=['qumix_k4v4','dllm_kvq_k4v4']
arms=['bf16']+[m+'_'+a for m in M for a in ('control','h17')]
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_bytes())
def write(f,b):
    t=f.with_name(f.name+'.tmp')
    t.write_bytes(b);t.replace(f)
def put(f,x):write(f,json.dumps(x,ensure_ascii=False,allow_nan=False).encode())
def freeze(f,b):
    if f.exists():assert f.read_bytes()==b,f
    else:write(f,b)
def table(name,rows):
    if not rows:return
    h=io.StringIO()
    w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
    w.writeheader();w.writerows(rows);write(O/name,h.getvalue().encode('utf-8-sig'))
def lock(f):
    h=f.open('a+')
    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:h.close();return None
    return h
def stamp(*a):print(time.strftime('%F %T %z'),*a,flush=True)
def loadcsv(f):return list(csv.DictReader(io.StringIO(f.read_text(encoding='utf-8-sig'))))
def init():
    global p,torch,cal,tok,conf,engine,policy
    sys.path.insert(0,str(A))
    import probe as p
    import torch
    conf=dict(revision=p.REV,local_files_only=True,trust_remote_code=True)
    tok=p.AutoTokenizer.from_pretrained(p.MODEL,**conf)
    policy=p.read(p.KV/'policy.json')
    assert policy['v_bits']==4
    cal=sha((p.QM/'calibration_k4v4.pt').read_bytes())
    engine=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace)
from collections import Counter
import socket
U=B/'dream_omni30_k4v4_h17_h21_24576_v1'
Z=B/'h40_offline_20261222_212032_baPr3G.zip'
H=B/'dream_h35_bf_audit_24576_v1'
S=O/'source'
F=O/'results'
def digest(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
def paths(j):
    k=j['key']
    return F/(k+'.json'),F/(k+'.jsonl.gz')
def cycle(t):
    for k in range(1,min(256,len(t)//3)+1):
        n=max(64,3*k)
        if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
    return 0
def grade(j,t):
    a=inputs[j['key']]
    raw=tok.decode(t,skip_special_tokens=False);text=tok.decode(t,skip_special_tokens=True)
    if j['ds']=='omni':
        pred,y,status=json.loads(sp.check_output([str(V),'-I',str(O/'judge.py'),'grade'],input=enc([a['prompt'],raw,a['gold']]),timeout=120))
    else:
        pred=p.answer(text,a['after']);y=int(pred in a['gold']);status='aime'
    return dict(raw_text=raw,text=text,pred=pred,correct=int(y),grade_status=status)
def verify(j,x,g):
    k=j['key'];t=x['token_ids']
    assert x['key']==k and x['protocol']==sig and x['action']==j['action'] and x['length']==len(t)<=24576 and x['correct'] in (0,1)
    assert digest(g)==x['trace_sha'] and x['terminal']==cycle(t),k
    if j['action']=='reuse':assert x['trace_sha']==j['source_trace'] and x['correct']==j['h17']
    n=c=a=s=0;commits={};split=None
    with gzip.open(g,'rt') as stream:
        for n,line in enumerate(stream,1):
            z=json.loads(line);q=z['q'];h=z['hidden'];b=z['block'];pr=z['probs'];ch=z['chosen']
            assert q and set(q+ch)<=set(h) and len(h)==len(z['tokens'])==len(pr) and all(math.isfinite(v) for v in pr)
            gap=max(pr)-sorted(pr)[-2] if len(h)>1 else 1
            gate=b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and gap<=.02
            assert gate==('local' in z),(k,n)
            if gate:
                c+=1;v=z['local_probs']
                assert len(v)==len(z['local_tokens'])==len(h) and all(math.isfinite(t0) for t0 in v)
                l=h[min(range(len(h)),key=lambda i:(-v[i],h[i]!=q[0],h[i]))]
                margin=max(v)-sorted(v)[-2]
                assert l==z['local'] and margin==z['margin']
                assert ch==([l] if margin/(gap+.001)>=1 else q),(k,n)
                a+=int(l!=q[0]);s+=int(ch!=q)
                if split is None and ch!=([l] if margin>=.01 else q):split=n
            else:assert ch==q
            for i in ch:
                assert b+i>=0 and b+i not in commits
                commits[b+i]=z['tokens'][h.index(i)]
    assert (n,c,a,s)==tuple(x[f] for f in ('passes','checks','proposed','changed')) and n>0,k
    assert all(commits.get(i)==v for i,v in enumerate(t)),k
    if j['action']=='reuse':assert split is None
    return split
def finish(j,res,g,extra):
    f,tr=paths(j);assert not f.exists()
    t=res['token_ids']
    x=dict(**res,**grade(j,t),**extra,key=j['key'],id=j['id'],ds=j['ds'],mode=j['mode'],action=j['action'],
        protocol=sig,budget=24576,trace_sha=digest(g),terminal=cycle(t),control=j['control'],h17=j['h17'],prompt_sha=j['prompt_sha'])
    x['first_ratio_change']=verify(j,x,g)
    x['expected_first']=j['first_pass_id']
    x['first_pass_matches']=x['first_ratio_change']==x['expected_first']
    if not x['first_pass_matches']:stamp('Review first pass',j['key'],x['expected_first'],x['first_ratio_change'])
    if tr.exists():tr.rename(O/'partial'/(tr.name+'.'+str(time.time_ns())))
    g.replace(tr);put(f,x)
def prepare():
    stamp('CPU validation H40 Ratio-1, cap 24576')
    assert digest(Z)=='ceb1526bf65680cfb9a670af5ee5c11a52dc45997d4ffb7f423dfcfd0dbd24ce'
    with zipfile.ZipFile(Z) as z:
        assert z.testzip() is None
        for n in ('plan.json','pending.json','protocol.json','first_divergence.csv','summary.csv','analysis.py','reused.zip'):
            freeze(S/('offline_'+n),z.read(n))
    jobs=read(S/'offline_plan.json')
    assert len(jobs)==len({j['key'] for j in jobs})==226
    assert [j for j in jobs if j['action']=='run']==read(S/'offline_pending.json')
    assert len({(j['ds'],j['id']) for j in jobs})==113
    for m,counts in zip(M,[(76,29),(76,30)]):
        for ds,n,total in zip(['aime','omni'],counts,[83,30]):
            assert Counter(j['action'] for j in jobs if j['ds']==ds and j['mode']==m)==Counter(run=n,reuse=total-n)
    assert read(U/'protocol.json')['cal']==cal
    omni=read(U/'plan.json');inputs={}
    for j in jobs:
        i=j['id'];k=j['key'];m=j['mode']
        assert k==f"{j['ds']}_{i}_{m}" and m in M
        if j['ds']=='omni':
            z=omni[str(i)];prompt=z['prompt'];gold=z['gold'];after=None
        else:
            kv=read(p.KV/f'kvq_{i}.json')['meta'];q=read(p.QM/f'qumix_{i}.json')
            prompt=kv['prompt'];gold=q['accepted_answers'];after=q['after_think'] if m==M[0] else kv['after_think']
            assert q['calibration_sha256']==cal and kv['policy_hash']==digest(p.KV/'policy.json')
        assert p.digest(prompt.encode())==j['prompt_sha']
        inputs[k]=dict(prompt=prompt,gold=gold,after=after)
    freeze(O/'inputs.json',enc(inputs));freeze(O/'plan.json',enc(jobs))
    for f in [A/'probe.py',p.KV/'policy.json',Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py',U/'engine.py',U/'grade.py']:
        freeze(S/f.name,f.read_bytes())
    original=(S/'engine.py').read_text()
    assert original.count('if margin>=.01:')==1
    freeze(O/'engine.py',original.replace('if margin>=.01:','if margin/((max(pr)-sorted(pr)[-2])+.001)>=1:').encode())
    files=[O/f for f in ['engine.py','h40.py','judge.py','inputs.json','plan.json']]+sorted(S.iterdir())
    freeze(O/'protocol.json',enc(dict(algorithm='Ratio-1 replaces .01 cutoff, Q token unchanged',cap=24576,block=32,threshold=.9,
        temperature=0,local_window=32,confidence=.60,gap=.02,epsilon=.001,ratio=1,cal=cal,model=str(p.MODEL),revision=str(p.REV),
        torch=str(torch.__version__),offline_sha=digest(Z),files={f.relative_to(O).as_posix():digest(f) for f in files})))
    sp.run([str(V),'-I',str(O/'judge.py'),'test'],check=True)
def reuse():
    with zipfile.ZipFile(S/'offline_reused.zip') as z:
        assert len(z.namelist())==30
        for j in jobs:
            f,tr=paths(j)
            if j['action']!='reuse' or f.exists():continue
            k=j['key'];b=z.read(k+'.json');x=json.loads(b);assert sha(b)==j['source_sha']
            g=O/'partial'/f'{k}.{time.time_ns()}.gz';g.write_bytes(z.read(k+'.jsonl.gz'))
            finish(j,{n:x[n] for n in ['token_ids','length','nfe']},g,{n:x[n] for n in ['passes','checks','proposed','changed']})
            stamp('Reused',k)
def run_slot():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    assert u.startswith('GPU-') and torch.cuda.device_count()==1
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,ck=p.load_qumix()
    assert ck==cal and not getattr(model.config,'use_sliding_window',False)
    stamp('Loaded',u,torch.cuda.get_device_name())
    for j in sorted(jobs,key=lambda j:-j['passes']):
        f,tr=paths(j)
        if j['action']!='run' or f.exists():continue
        lease=lock(Q/(j['key']+'.lock'))
        if lease is None:continue
        with lease:
            if f.exists():continue
            if shutil.disk_usage(O).free<5*2**30:raise RuntimeError('disk low')
            k=j['key'];stamp('Starting',k,u)
            part=O/'partial'/f'{k}.{time.time_ns()}.gz'
            r=dict(name='h17',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={})
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
            with gzip.open(part,'xt',compresslevel=2) as stream:
                r['trace']=stream
                res=engine['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,inputs[k]['prompt'],branch=r)
            torch.cuda.synchronize()
            extra=dict(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),gpu=u,device=torch.cuda.get_device_name(),
                **{n:r[n] for n in ('passes','checks','proposed','changed')})
            put(part.with_suffix('.raw'),dict(**res,**extra))
            finish(j,res,part,extra)
            stamp('Verified',k,res['length'],extra['changed'],read(f)['correct'])

def report(final=False):
    rows=[]
    for j in jobs:
        f,tr=paths(j)
        if not f.exists():continue
        if final or f not in cache:
            x=read(f)
            assert verify(j,x,tr)==x['first_ratio_change']
            cache[f]={k:v for k,v in x.items() if k not in ('token_ids','text','raw_text')}
        rows.append(cache[f])
    table('per_id.csv',rows)
    n=226-len(rows)
    lines=[f'Checked {len(rows)}/226 | reuse 15 | GPU done {len(rows)-15}/211 | remaining {n}']
    for ds in ('aime','omni'):
        for m in M:
            sub=[x for x in rows if x['ds']==ds and x['mode']==m]
            c,h,y=[sum(x[k] for x in sub) for k in ('control','h17','correct')]
            fix=sum(x['correct']>x['h17'] for x in sub);loss=sum(x['correct']<x['h17'] for x in sub)
            review=sum(x['grade_status'] not in ('integer','math_verify','aime') for x in sub)
            lines.append(f'{ds} {m} n={len(sub)} control={c} H17={h} Ratio1={y} fixed_vs_H17={fix} spoiled_vs_H17={loss} review={review}')
    lines.append('First pass mismatch vs offline: '+str([x['key'] for x in rows if not x['first_pass_matches']]))
    write(O/'summary.txt',('\n'.join(lines)+'\n').encode());stamp(lines[0])
    if final:
        assert n==0
        files=[f for d in (O,F,S) for f in sorted(d.iterdir()) if f.is_file() and f.suffix in ('.csv','.json','.gz','.txt','.log','.py','.sh','.zip') and f.name not in ('h40.zip','manifest.json')]
        tmp=O/'h40.zip.part';dest=O/'h40.zip'
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            hashes={}
            for f in files:
                name=f.relative_to(O).as_posix();b=f.read_bytes();hashes[name]=sha(b)
                z.writestr(name,b,compress_type=zipfile.ZIP_STORED if f.suffix in ('.gz','.zip') else zipfile.ZIP_DEFLATED)
            z.writestr('manifest.json',enc(hashes))
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
            for name,h in hashes.items():assert sha(z.read(name))==h
        tmp.replace(dest);h=digest(dest)
        write(O/'h40.zip.sha256',(h+'  h40.zip\n').encode())
        put(O/'FINISHED',dict(checked=226,sha256=h));stamp('ZIP OK',dest,h)
    return n
def cards():
    s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=25)
    return {i:(u,int(f)) for i,u,f,k in csv.reader(s.splitlines(),skipinitialspace=True) if i in '0123456' and len(i)==1 and k=='Default' and f.isdigit() and int(f)>=57344}
def manage():
    live={};delay={};fatal=False
    n=report()
    while n or live:
        for i,(proc,path) in list(live.items()):
            rc=proc.poll()
            if rc is None:continue
            del live[i];stamp('Exit GPU',i,rc)
            if rc:
                tail=path.read_text(errors='replace')[-1600:];print(tail)
                if re.search('out of memory|OutOfMemoryError|devices are busy|disk low|No space left',tail,re.I):delay[i]=time.time()+900
                else:fatal=True
        n=report()
        if live and not n:time.sleep(2);continue
        if fatal and not live:raise RuntimeError('Worker error, see gpu logs. Saved results retained.')
        if not fatal and len(live)<min(n,3) and shutil.disk_usage(O).free>=5*2**30:
            try:info=cards()
            except (sp.SubprocessError,OSError) as e:stamp(e);info={}
            for i,(u,free) in sorted(info.items(),key=lambda z:-z[1][1]):
                if len(live)>=min(n,3):break
                if i in live or time.time()<delay.get(i,0):continue
                h=lock(L/(u+'.lock'))
                if h is None:continue
                with h:
                    time.sleep(2)
                    try:
                        if cards().get(i,('',0))[0]!=u:continue
                    except (sp.SubprocessError,OSError) as exc:stamp(exc);continue
                    path=O/f'gpu{i}_{time.time_ns()}.log'
                    with path.open('x') as out:
                        proc=sp.Popen([sys.executable,'-P','-u',__file__,'slot',i,u],stdout=out,stderr=sp.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u),pass_fds=(9,h.fileno()))
                    live[i]=(proc,path);stamp('GPU',i,'PID',proc.pid,'log',path)
        stamp('Active GPUs',sorted(live),'free disk GiB',shutil.disk_usage(O).free//2**30)
        if n or live:time.sleep(45)
    report(True)
def main():
    global jobs,inputs,sig,cache
    role=sys.argv[1]
    assert __debug__ and role in ('manage','slot') and os.fstat(9)
    if role=='manage':assert os.environ['CUDA_VISIBLE_DEVICES']==''
    else:assert sys.argv[2] in list('0123456') and os.environ['CUDA_VISIBLE_DEVICES']==sys.argv[3]
    init()
    if role=='manage':prepare()
    protocol=read(O/'protocol.json');sig=digest(O/'protocol.json')
    assert protocol['cal']==cal and str(p.REV)==protocol['revision']
    for name,h in protocol['files'].items():assert digest(O/name)==h,name
    jobs=read(O/'plan.json');inputs=read(O/'inputs.json');cache={}
    exec(compile((O/'engine.py').read_text(),'engine.py','exec'),engine)
    if role=='manage':
        reuse();manage()
    else:run_slot()
if __name__=='__main__':main()

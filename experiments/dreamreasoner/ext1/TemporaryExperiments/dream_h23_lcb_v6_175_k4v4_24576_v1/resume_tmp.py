import sys,os,math,csv,json,hashlib,time,gzip,zipfile,shutil,importlib,subprocess as sp,fcntl,re,io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
O=Path(__file__).resolve().parent
B=Path('/data/users/evgeniystep/quantization/DLLMQuaRot/out/aime2019_2026')
A=B/'dream_attention_commit_0db22f27bf38'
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
def score_first(fit,prompt,x):
    v=sorted(x['probs'],reverse=True);t=v[0];g=t-v[1] if len(v)>1 else 1.
    k=len(x['q'])
    gate=x['block']>=32 and k==1 and len(v)>1 and t<=.6 and g<=.02
    features={**prompt_features(prompt),**snapshot([[k,t,sum(v)/len(v),g,g<=.02,t<=.6,t<.9,gate,0,0]])}
    assert set(features)==set(fit['cols'])
    a=np.array([features[k] for k in fit['cols']])
    return float(np.r_[1.,(a-fit['mu'])/fit['sd']]@fit['w']),features
def prompt_features(s):
    return dict(chars=len(s),words=len(s.split()),digits=sum(x.isdigit() for x in s),
        numbers=len(re.findall(r'\d+',s)),operators=sum(s.count(x) for x in '+-=*/^<>'),
        latex=s.count(chr(92)),brackets=sum(s.count(x) for x in '({['))
def snapshot(rows):
    a=np.array(rows,float)
    names='take top hidden_avg gap close low forced gate churn jump'.split()
    out={k:float(v) for k,v in zip(names,a.mean(0))}
    out.update(top_sd=a[:,1].std(),gap_sd=a[:,3].std(),top_min=a[:,1].min(),
        top_shift=a[-1,1]-a[0,1],passes=len(rows))
    return out

def setup():
    plan={}
    for n,x in enumerate(read(O/'tasks.json'),1):
        content=x['question_content']+'\nSolve this task in Python 3 using standard input and standard output. Put the complete runnable program in a single final ```python code block. Do not include tests.'
        if x['starter_code']:
            content=x['question_content']+'\nImplement the given Python 3 interface. Preserve the Solution class and method signature. Include all imports. Return a single complete final Python code block, without tests or stdin handling.\n```python\n'+x['starter_code']+'\n```'
        prompt=tok.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert x['question_content'].strip() in prompt
        plan[str(n)]=dict(**x,prompt=prompt)
    assert len(plan)==175
    freeze(O/'plan.json',json.dumps(plan,ensure_ascii=False).encode())
    models=read(O/'h21_frozen.json')
    for m in M:score_first(models[m],prompt,dict(probs=[.4,.39],q=[1],block=0))
    for f in [A/'probe.py',Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py',p.KV/'policy.json']:
        freeze(O/('source_'+f.name),f.read_bytes())
    freeze(O/'engine_snapshot.txt',(O/'engine.py').read_bytes())
    sig=dict(cap=24576,block=32,threshold=.9,temperature=0,model=str(p.MODEL),revision=p.REV,cal=cal,
        torch=str(torch.__version__),sha={f.name:sha(f.read_bytes()) for f in sorted(O.iterdir()) if f.name.startswith('source_') or f.name in ['pilot.py','grade.py','engine.py','plan.json','h21_frozen.json','aime_features.csv','aime_labels.csv']})
    freeze(O/'protocol.json',json.dumps(sig,sort_keys=True).encode())

    print('CPU OK | 175 IDs x 5 arms | cap 24576 | H21 frozen on AIME | GPU 7 excluded')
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
    exec(compile((O/'engine.py').read_text(),'engine.py','exec'),engine)
def checked(f):
    x=read(f)
    assert x['sig']==sig and f.stem==str(x['id'])+'_'+x['arm'] and x['length']==len(x['token_ids'])<=24576,f
    tr=f.with_suffix('.jsonl.gz')
    assert x['trace_sha']==sha(tr.read_bytes()),tr
    return x
def slot():
    init()
    assert cal==read(O/'protocol.json')['cal']
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,ck=p.load_qumix()
    assert ck==cal and not getattr(model.config,'use_sliding_window',False)
    for i,arm,f in jobs:
        if os.getenv('LCB_SKIP30')=='1' and int(i)<=30:continue
        if f.exists():continue
        lease=lock(Q/(f.stem+'.lock'))
        if lease is None:continue
        with lease:
            if f.exists():continue
            if shutil.disk_usage(O).free<10*2**30:raise RuntimeError('disk low')
            tr=f.with_suffix('.jsonl.gz');part=f.with_suffix('.jsonl.part')
            for old in (tr,part,f.with_suffix('.json.tmp')):
                if old.exists():old.rename(O/'partial'/(old.name+'.'+str(time.time_ns())))
            stamp('Starting',f.name)
            m=arm.rsplit('_',1)[0]
            r=dict(name='h17' if arm.endswith('_h17') else 'control',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={})
            prompt=plan[i]['prompt']
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            with gzip.open(part,'wt',compresslevel=2) as stream:
                r['trace']=stream
                res=engine['replay'](model,tok,gen,dict(mode=m,query_offsets=[]),policy['policy'],qm,params,prompt,branch=r)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            ids=res['token_ids']
            assert len(ids)<=24576 and r['passes']>0
            with gzip.open(part,'rt') as stream:assert sum(1 for _ in stream)==r['passes']
            x=dict(**res,id=int(i),arm=arm,sig=sig,first=r['first'],text=tok.decode(ids,skip_special_tokens=True),
                raw_text=tok.decode(ids,skip_special_tokens=False),seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
                gpu=os.getenv('CUDA_VISIBLE_DEVICES'),trace_sha=sha(part.read_bytes()),**{k:r[k] for k in ('changed','checks','passes','proposed')})
            part.replace(tr);put(f,x);checked(f)
            stamp('Verified',f.name,'length',len(ids),'NFE',res['nfe'],'checks',r['checks'])
def report(final=False):
    found={}
    for i,arm,f in jobs:
        if f.exists():
            if f not in cache:cache[f]={k:v for k,v in checked(f).items() if k not in ('raw_text','text','token_ids')}
            found[i,arm]=cache[f]
    rows=[];routes=[]
    for (i,arm),x in found.items():
        rows.append({k:v for k,v in x.items() if k not in ('token_ids','text','raw_text','first')})
    for i in plan:
        for m in M:
            c=found.get((i,m+'_control'));h=found.get((i,m+'_h17'))
            if not c or not h:continue
            if c['first']!=h['first']:
                stamp('H21 excluded, first pass mismatch',i,m)
                continue
            score,feats=score_first(models[m],plan[i]['prompt'],c['first'])
            routes.append(dict(id=int(i),mode=m,selected=h['arm'] if score>0 else c['arm'],score=score,**feats))
    table('progress.csv',rows);table('h21_routes.csv',routes)
    lines=[f'Checked {len(rows)}/875 | remaining {875-len(rows)} | H21 offline {len(routes)}/350']
    for arm in arms:lines.append(f"{arm} {sum(a==arm for _,a in found)}/175")
    msg='\n'.join(lines)+'\n';write(O/'summary.txt',msg.encode());stamp(lines[0])
    if final:
        assert len(found)==875
        for _,_,f in jobs:checked(f)
        table('per_id.csv',[dict(**x,question_id=plan[str(x['id'])]['question_id']) for x in rows])
        z=O/'h23_v6_generation.zip.part'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as ar:
            for f in sorted(O.iterdir()):
                if f.is_file() and f.suffix in ('.csv','.json','.gz','.txt','.log','.py','.sh'):ar.write(f,f.name)
        with zipfile.ZipFile(z) as ar:assert ar.testzip() is None
        dest=O/'h23_v6_generation.zip';z.replace(dest)
        with dest.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
        write(O/'GENERATION_FINISHED',f'875/875 H21 {len(routes)}/350\n{dest}\nSHA256 {digest}\n'.encode())
        stamp('COMPLETE',dest)
    return 875-len(found)
def cards():
    s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=60)
    return {i:(u,int(f)) for i,u,f,k in csv.reader(s.splitlines(),skipinitialspace=True) if i in '0123456' and len(i)==1 and k=='Default' and f.isdigit() and int(f)>=57344}
def reuse30():
    old=B/'dream_h23_lcb30_k4v4_24576_v1'
    if not old.is_dir():return True
    global hold
    hold=lock(old/'queue.lock')
    if hold is None:return False
    if not (old/'protocol.json').exists():return True
    prior=read(old/'protocol.json');current=read(O/'protocol.json')
    for k in current:
        if k!='sha':assert prior[k]==current[k],k
    for k,h in current['sha'].items():
        if k not in ('plan.json','pilot.py'):assert prior['sha'][k]==h,k
    assert prior['sha']['pilot.py']=='9717f00285e1e54d01d38b3b2ad622c0c16a656009dfe090f8cac0c89451eba1'
    assert prior['sha']['plan.json']==sha((old/'plan.json').read_bytes())
    before=read(old/'plan.json')
    count=0
    for i,arm,f in jobs:
        if int(i)>30 or f.exists():continue
        assert before[i]['question_id']==plan[i]['question_id'] and before[i]['prompt']==plan[i]['prompt']
        src=old/f.name
        if not src.is_file():continue
        x=read(src)
        assert x['sig']==sha((old/'protocol.json').read_bytes()) and x['id']==int(i) and x['arm']==arm
        raw=src.with_suffix('.jsonl.gz').read_bytes()
        assert sha(raw)==x['trace_sha'] and len(x['token_ids'])==x['length']
        freeze(f.with_suffix('.jsonl.gz'),raw)
        x['original_signature']=x['sig'];x['sig']=sig
        put(f,x);checked(f);count+=1
    stamp('Reused verified pilot generations',count)
    return True
def manage():
    ready=reuse30()
    if not ready:stamp('Pilot active. Processing other 145 tasks first.')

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
        if not ready and not live:ready=reuse30()
        n=report()
        if not ready and not live and not any(int(i)>30 and not f.exists() for i,a,f in jobs):
            stamp('Waiting for original pilot');time.sleep(60);continue
        if live and not n:time.sleep(2);continue
        if fatal and not live:raise RuntimeError('Worker error, see gpu logs. Saved results retained.')
        if not fatal and len(live)<min(n,1) and shutil.disk_usage(O).free>=10*2**30:
            try:info=cards()
            except (sp.SubprocessError,OSError) as e:stamp(e);info={}
            for i,(u,free) in sorted(info.items(),key=lambda z:-z[1][1]):
                if len(live)>=min(n,1):break
                if i in live or time.time()<delay.get(i,0):continue
                h=lock(L/(u+'.lock'))
                if h is None:continue
                with h:
                    time.sleep(2)
                    try:current=cards()
                    except (sp.SubprocessError,OSError):continue
                    if current.get(i,('',0))[0]!=u:continue
                    path=O/f'gpu{i}_{time.time_ns()}.log'
                    with path.open('x') as out:
                        proc=sp.Popen([sys.executable,'-P','-u',__file__,'slot'],stdout=out,stderr=sp.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,LCB_SKIP30=str(int(not ready))),pass_fds=(9,h.fileno()))
                    live[i]=(proc,path);stamp('GPU',i,'PID',proc.pid,'log',path)
        stamp('Active GPUs',sorted(live),'free disk GiB',shutil.disk_usage(O).free//2**30)
        if n or live:time.sleep(45)
    report(True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        init();setup();sys.exit()
    plan=read(O/'plan.json');models=read(O/'h21_frozen.json');sig=sha((O/'protocol.json').read_bytes())
    jobs=[(i,a,O/f'{i}_{a}.json') for i in plan for a in arms]
    cache={}
    if sys.argv[1]=='slot':slot()
    elif sys.argv[1]=='manage':manage()

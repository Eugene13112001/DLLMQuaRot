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
def train(m):
    labels={int(r['id']):int(r['delta']) for r in loadcsv(T/'labels.csv') if r['mode']==m and r['delta']!=''}
    g=[r for r in loadcsv(T/'features.csv') if r['mode']==m and r['window']=='first' and int(r['id']) in labels]
    cols=[k for k in g[0] if k not in ('id','mode','year','window','observed')]
    ids=[int(r['id']) for r in g]
    assert len(set(ids))==len(g)==len(labels)==83
    y=np.array([labels[i] for i in ids])
    assert (sum(y==1),sum(y==-1))==((8,5) if m==M[0] else (10,5))
    X=np.array([[float(r[k]) for k in cols] for r in g])
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
    Z=np.column_stack([np.ones(len(g)),(X-mu)/sd])
    P=np.eye(Z.shape[1]);P[0,0]=0
    w=np.linalg.solve(Z.T@Z+20*P,Z.T@y)
    return dict(ids=ids,cols=cols,mu=mu.tolist(),sd=sd.tolist(),w=w.tolist(),ridge=20)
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

selection={"4098": "e4241035251eac680306e0734681ea5b6e09ae40f75c850b500c51c4e5c9c689", "1734": "7ef55515a6fda96eacc151066b924a61c3a85560505a18371627e843d7797b80", "1838": "77f6890faee9dd375fb8df5c104cf55b25b025153321a8380ef158ed95d1e305", "2577": "64e53dc1523d1aafa8d013489632e4d756404305fec154694c40c81f304a5703", "451": "4886694f8bd6b90999bd653aa250f53a1529e796b947092cc0fa2d65b15a90c2", "3835": "258f736b9ffc6f6ad0a2bfb56371c4124ee53c4ce8cd2d1320ca426c483add82", "1779": "baee9b634122d4b609745c104bd78d4b6bab5c51394ff3b5adaa7f9fc5abbffb", "2592": "639b419bf7a148da58ba07eedb5e0955858e3e4b05c5f2216e9b42d38ca02890", "1563": "188c60f1a1dfa27936ad894e2abbf56e5a333803d5832e5eae19e618f5f5be32", "2555": "24573275f676c19708a5f3190086a504725b26b4d45eb33ff2487934e9e9a438", "1074": "a021ed470749a82a6963f8d87c27449c1dacc50b47cb55f56b7ed3b1721a85e2", "1650": "4828d7210f7b2e2be76998cd40d2a820ca90c3f243e6a384da4eefcc8a62f5eb", "2656": "3d63ad160ca4de40812c86f5face28a082724deb0f712256c0996d399de82e2b", "1448": "ddb61aae7669518e6f2ea443e5fcaad31a765a53c5c217cb9e70562f2075df9c", "1364": "b5b1226c764c281eee0481c47dbf0f16e38033fe961adc524a873d5b0d93ef4b", "2234": "d0f5dd8b01bc08e071278070cc78ad28568e854b58d11e0d5eff50e0b84b05b2", "3871": "fa2a56684f954b801829687ce13a61e6826a6ca03ced6fbb7f74de380e4e49f9", "792": "2f0c527b74a3c4e769d68ec85c5d5c0b71ca203567af2bb889578c2106b6e20c", "1505": "b77d81ff576e15dfa48e102442784194603d01cd57ca3c216808ed53b801351c", "4354": "d08e3a84a16b61a793578a8f3ce4131663ed463e60609089b3b96ede25dfb0eb", "3819": "473d2e4abf56487d24e2f5325a24313f57f5bcd6e733ae0a0a0c4a1c329bcf78", "2330": "d75b15f0d708fbda975588a628573ec318a171a49900abb3769e7ad143ad767f", "3222": "253f310bd4a16e95ec9ee88a93dd4c090be460b5b39d61c95499de005cbb43e7", "4265": "e732f2f0bac357dabdc89568ae698cb3e74e41cdc7011340e948162782b92b31", "3937": "d5490725fb9f0dfa1a3475fa05ba886068cafc5d44d6baa541d1e269459990ce", "3253": "623d3d6ce419a421019eac45306691b62594157b682920dc802b1b9e9a368469", "1606": "200b0aefa24af059b53a25d3d3f3d06344574ff5ec5b80c58611e8ee80e95890", "3241": "3286ef49a1232a01069ba7fff72a60b783818df0a323970e27c771bb984a7fb3", "2530": "c2f51ea072cf909d59ae1d804aee78fffd218c299f74b535faf34c2d3ee9cc16", "120": "43311fa11cc2a7d8d4a6e031364eecc534de0ddbc70ec8ce50ac401de6e0a6d1"}
def setup():
    raw=(U/'test.jsonl').read_bytes()
    assert sha(raw)=='7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168'
    rows=list(map(json.loads,raw.splitlines()))
    audit={int(r['line']):r for r in loadcsv(U/'by_problem.csv')}
    assert len(rows)==len(audit)==4428 and len(selection)==30
    assert 'AIME prompt substring check 90 /90' in (U/'report.txt').read_text() or 'AIME prompt substring check 90 /90' in (U/'queue.log').read_text()
    assert not any(r['aime_matches'] for r in audit.values())
    plan={}
    for key,h in selection.items():
        i=int(key);x=rows[i-1];r=audit[i]
        assert sha(x['problem'].encode())==h==r['problem_sha256'] and r['integer']=='1' and r['first_line']==key
        prompt=tok.apply_chat_template([dict(role='user',content=x['problem']+'\nPlease put your final answer in \\boxed{}.')],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        assert isinstance(prompt,str) and x['problem'].strip() in prompt
        plan[key]=dict(problem=x['problem'],gold=x['answer'].strip(),prompt=prompt,difficulty=x['difficulty'],source=x['source'],domain=x['domain'])
    freeze(O/'plan.json',json.dumps(plan,ensure_ascii=False).encode())
    for name in ['features.csv','labels.csv']:freeze(O/('aime_'+name),(T/name).read_bytes())
    models={m:train(m) for m in M}
    freeze(O/'h21_frozen.json',json.dumps(models).encode())
    sample=dict(probs=[.4,.39],q=[1],block=0)
    for m in M:score_first(models[m],prompt,sample)
    for f in [A/'probe.py',Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py',p.KV/'policy.json']:
        freeze(O/('source_'+f.name),f.read_bytes())
    freeze(O/'engine_snapshot.txt',(O/'engine.py').read_bytes())
    sig=dict(cap=24576,block=32,threshold=.9,temperature=0,model=str(p.MODEL),revision=p.REV,cal=cal,
        torch=str(torch.__version__),sha={f.name:sha(f.read_bytes()) for f in sorted(O.iterdir()) if f.name.startswith('source_') or f.name in ['pilot.py','grade.py','engine.py','plan.json','h21_frozen.json','aime_features.csv','aime_labels.csv']})
    freeze(O/'protocol.json',json.dumps(sig,sort_keys=True).encode())
    sp.run([str(V),'-I',str(O/'grade.py'),'test'],check=True)
    print('CPU OK | 30 IDs x 5 arms | cap 24576 | H21 frozen on AIME | GPU 7 excluded')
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
        if f.exists():continue
        lease=lock(Q/(f.stem+'.lock'))
        if lease is None:continue
        with lease:
            if f.exists():continue
            if shutil.disk_usage(O).free<5*2**30:raise RuntimeError('disk low')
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
            if f not in cache:cache[f]=checked(f)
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
    lines=[f'Checked {len(rows)}/150 | remaining {150-len(rows)} | H21 offline {len(routes)}/60']
    for arm in arms:lines.append(f"{arm} {sum(a==arm for _,a in found)}/30")
    msg='\n'.join(lines)+'\n';write(O/'summary.txt',msg.encode());stamp(lines[0])
    if final:
        assert len(found)==150
        for _,_,f in jobs:checked(f)
        sp.run([str(V),'-I',str(O/'grade.py'),'all'],check=True)
        z=O/'pilot.zip.part'
        with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as ar:
            for f in sorted(O.iterdir()):
                if f.is_file() and f.suffix in ('.csv','.json','.gz','.txt','.log','.py','.sh'):ar.write(f,f.name)
        with zipfile.ZipFile(z) as ar:assert ar.testzip() is None
        dest=O/'pilot.zip';z.replace(dest)
        with dest.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
        write(O/'FINISHED',f'150/150 H21 {len(routes)}/60\n{dest}\nSHA256 {digest}\n'.encode())
        stamp('COMPLETE',dest)
    return 150-len(found)
def cards():
    s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=25)
    return {i:(u,int(f)) for i,u,f,k in csv.reader(s.splitlines(),skipinitialspace=True) if i in '0123456' and len(i)==1 and k=='Default' and f.isdigit() and int(f)>=65536}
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
                    if cards().get(i,('',0))[0]!=u:continue
                    path=O/f'gpu{i}_{time.time_ns()}.log'
                    with path.open('x') as out:
                        proc=sp.Popen([sys.executable,'-P','-u',__file__,'slot'],stdout=out,stderr=sp.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=u),pass_fds=(9,h.fileno()))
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

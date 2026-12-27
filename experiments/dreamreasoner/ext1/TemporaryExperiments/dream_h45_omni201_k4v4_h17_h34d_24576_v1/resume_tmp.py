import sys,os,math,csv,json,hashlib,time,gzip,zipfile,shutil,importlib,subprocess as sp,fcntl,re,io
from pathlib import Path
from types import SimpleNamespace
import numpy as np
O=Path(__file__).resolve().parent
B=Path('/data/users/evgeniystep/quantization/DLLMQuaRot/out/aime2019_2026')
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
def terminal(t):
    for k in range(1,min(256,len(t)//3)+1):
        n=max(64,3*k)
        if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
    return 0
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

def detect(t):
    # Equivalent earliest end and shortest period, testing only matching last tokens.
    loc=defaultdict(deque)
    for i,x in enumerate(t):
        prev=loc[x]
        while prev and i-prev[0]>256:prev.popleft()
        end=i+1
        if end>=256:
            for a in reversed(prev):
                p=i-a
                if 3*p>end:break
                lo=end-max(256,3*p)
                if t[lo:end-p]==t[lo+p:end]:
                    while lo and t[lo-1]==t[lo+p-1]:lo-=1
                    return lo,end,p
        prev.append(i)
    return None


from collections import defaultdict,deque


F=O/'results'
def digest(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
P=B/'dream_omni30_k4v4_h17_h21_24576_v1'
D=B/'dream_h34_rewind_24576_v1/h34.zip'
def select():
    raw=(U/'test.jsonl').read_bytes()
    assert sha(raw)=='7c87be8ee41ac7c7a597ef5a5500e84bd2b639a85a06db3da7f69bf9a32ef168'
    rows=list(map(json.loads,raw.splitlines()))
    chosen=[]
    for r in loadcsv(U/'by_problem.csv'):
        if r['line']!=r['first_line'] or r['integer']!='1' or float(r['difficulty'])<6:continue
        i=r['line'];x=rows[int(i)-1]
        assert not r['aime_matches'] and sha(x['problem'].encode())==r['problem_sha256'] and x['answer'].strip()==r['answer']
        prompt=tok.apply_chat_template([dict(role='user',content=x['problem']+'\nPlease put your final answer in \\boxed{}.')],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        chosen.append(dict(id=i,prompt=prompt,gold=r['answer'],difficulty=r['difficulty'],source=r['source'],domain=r['domain'],problem_sha=r['problem_sha256'],pilot=int(i in pilot)))
    assert len(chosen)==len({r['problem_sha'] for r in chosen})==201 and sum(r['pilot'] for r in chosen)==20
    return sorted(chosen,key=lambda r:(-r['pilot'],sha(('h45|'+r['problem_sha']).encode())))
def setup():
    global jobs,sig,pilot
    pilot=read(P/'plan.json')
    if sys.argv[1]=='manage':
        sp.run([str(V),'-I',str(O/'judge.py'),'test'],check=True)
        sel=select()
        jobs=[]
        for r in sel:
            for arm in arms:
                jobs.append(dict(r,arm=arm,key=r['id']+'_'+arm,mode=arm.rsplit('_',1)[0],is_h17=arm.endswith('_h17')))
        freeze(O/'plan.json',enc(jobs))
        table('selection.csv',sel)
    jobs=read(O/'plan.json')
    assert len(jobs)==len({j['key'] for j in jobs})==1005
    files=[O/'h45.py',O/'engine.py',O/'judge.py',O/'plan.json',A/'probe.py',Path(p.kv.__file__),p.KV/'policy.json',p.QM/'quant_runner_k4v4.py',U/'by_problem.csv',P/'protocol.json',P/'plan.json']
    cfg=dict(cap=24576,block=32,threshold=.9,temperature=0,model=str(p.MODEL),revision=p.REV,cal=cal,torch=str(torch.__version__),files={str(Path('/data/users/evgeniystep/quantization/DLLMQuaRot/out/aime2019_2026/dream_h45_omni201_k4v4_h17_h34d_24576_v1')/f.name if f.parent==O else f):digest(f) for f in files},primary='181 nonpilot IDs, hybrid vs control, paired exact two-sided McNemar, Holm across quantizers')
    if sys.argv[1]=='manage':
        for n,f in enumerate(files[4:]):freeze(O/'source'/(str(n)+'_'+f.name),f.read_bytes())
        freeze(O/'protocol.json',enc(cfg))
    assert enc(cfg)==(O/'protocol.json').read_bytes()
    sig=sha(enc(cfg))
    exec(compile((O/'engine.py').read_text(),'engine.py','exec'),engine)
def grade(j,t):
    raw=tok.decode(t,skip_special_tokens=False)
    return json.loads(sp.check_output([str(V),'-I',str(O/'judge.py'),'grade'],input=enc([j['prompt'],raw,j['gold']]),timeout=90,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')))
def import_old(j,a,z,x,blob,origin):
    f,g=paths(j,a)
    assert sha(blob)==x['trace_sha'] and len(x['token_ids'])==x['length']<=z['limit']
    assert len(x['token_ids'])+z['discarded']<=24576
    assert sum(1 for line in gzip.GzipFile(fileobj=io.BytesIO(blob)) if json.loads(line))==x['passes']
    y=dict(x);y.update(j);y.update(sig=sig,arm=a,plan=z,terminal=terminal(x['token_ids']),origin=origin,nfe=x.get('nfe',x.get('replay_nfe')),edits=int(a=='D'))
    if g.exists():g.rename(O/'partial'/(g.name+str(time.time_ns())))
    write(g,blob);put(f,y)
def reuse():
    pr=read(P/'protocol.json')
    ok=all(pr[k]==read(O/'protocol.json')[k] for k in ('cap','block','threshold','temperature','model','revision','cal','torch'))
    ok=ok and all(digest(f)==pr['sha'].get('source_'+f.name) for f in [A/'probe.py',Path(p.kv.__file__),p.KV/'policy.json',p.QM/'quant_runner_k4v4.py'])
    ok=ok and digest(P/'plan.json')==pr['sha']['plan.json']
    arc=zipfile.ZipFile(D) if D.is_file() and digest(D)=='4aa1a0a8fa29f2d2eaccc9735c12b72d36510480b39240b4a7a021fc2e5c8f76' else None
    status=[]
    for j in jobs:
        if not j['pilot']:continue
        k=j['key'];src=P/(k+'.json');f,g=paths(j,'base')
        info=dict(key=k,base='missing',D='none');status.append(info)
        try:
            if not f.exists():
                assert ok,'pilot protocol mismatch'
                assert all(j[v]==pilot[j['id']][v] for v in ['prompt','gold'])
                x=read(src)
                assert x['sig']==digest(P/'protocol.json') and x['arm']==j['arm'] and str(x['id'])==j['id']
                import_old(j,'base',dict(first=0,limit=24576,discarded=0),x,src.with_suffix('.jsonl.gz').read_bytes(),'pilot')
            x=check(j,'base');info['base']=x.get('origin','H45')
            z=choose(x['token_ids'],g) if j['is_h17'] else {}
            if z.get('first'):
                z['source_trace']=x['trace_sha']
                if not paths(j,'D')[0].exists():
                    info['D']='pending';assert arc,'no verified H34'
                    stem='omni_'+j['id']+'_'+j['mode']+'_D'
                    y=json.loads(arc.read(stem+'.json'))
                    assert y['source_sha']==digest(src) and y['trace_source_sha']==x['trace_sha']
                    assert all(y[t]==z[t] for t in ['first','trigger','limit','rollback','onset','period','detected','position','old_position','discarded'])
                    assert y['token_ids'][:z['rollback']]==x['token_ids'][:z['rollback']]
                    import_old(j,'D',z,y,arc.read(stem+'.jsonl.gz'),'H34-D')
                info['D']=check(j,'D').get('origin','H45')
        except Exception as e:info['reason']=repr(e);stamp('Pilot review',k,repr(e))
    if arc:arc.close()
    table('reuse.csv',status)
    stamp('Pilot reuse',sum(r['base']=='pilot' for r in status),'H34-D',sum(r['D']=='H34-D' for r in status),'new base remaining',sum(not paths(j,'base')[0].exists() for j in jobs))
    for j in jobs:
        if not j['pilot'] or (F/(j['key']+'.json')).exists() or not paths(j,'base')[0].exists():continue
        x=check(j,'base')
        if j['is_h17'] and choose(x['token_ids'],paths(j,'base')[1])['first'] and not paths(j,'D')[0].exists():continue
        solve(j,None,None,None,None)
def stream(g):
    with gzip.open(g,'rt') as h:
        for line in h:yield json.loads(line)
def choose(t,g):
    hit=detect(t)
    if not hit:return dict(first=0,reason='no_alarm',limit=24576,discarded=0)
    onset,end,k=hit
    off=next(stream(g))['block']
    floor=lambda v:off+32*((v-off)//32)
    trigger=min(len(t),floor(end-1)+32)
    rb=max(0,floor(onset)-64) if trigger<24576 else trigger
    limit=(24576-trigger+rb)//32*32
    z=dict(onset=onset,detected=end,period=k,trigger=trigger,rollback=rb,discarded=trigger-rb,limit=limit,first=0,reason='cap')
    if trigger>=24576:return z
    hist=[x for x in stream(g) if x['block']<trigger]
    n=target(hist,rb,onset,trigger)
    if not n:return dict(z,reason='no_candidate')
    x=hist[n-1];order=candidates(x);b=x['block'];v=x['chosen'][0]
    alt=[k for k in order if k!=v];far=[k for k in alt if abs(k-v)>=17]
    pick=far[0] if far else min(alt,key=lambda k:(-abs(k-v),order.index(k)))
    assert b<limit and pick!=v
    return dict(z,first=n,reason='edit',choice=[pick],position=b+pick,old_position=b+v,
      discarded_passes=sum(x['block']>=rb for x in hist),discarded_checks=sum(x['block']>=rb and 'local' in x for x in hist))
def paths(j,a):
    k=j['key']+'_'+a
    return F/(k+'.json'),F/(k+'.jsonl.gz')
def check(j,a):
    f,g=paths(j,a);x=read(f)
    assert x['sig']==sig and x['key']==j['key'] and x['arm']==a and digest(g)==x['trace_sha'],f
    assert len(x['token_ids'])==x['length']<=x['plan']['limit']
    return x
def solve(j,model,gen,qm,params):
    from itertools import islice
    def run(a,z,src=None):
        f,g=paths(j,a)
        if f.exists():
            x=check(j,a);assert x['plan']==z
            return x
        ref=[] if src is None else list(islice(stream(src),z['first']))
        r=dict(name='h17' if j['is_h17'] else 'control',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={},edits=0,ref=ref,plan=z,limit=z['limit'])
        part=O/'partial'/f'{f.stem}.{time.time_ns()}.gz'
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        with gzip.open(part,'xt',compresslevel=2) as h:
            r['trace']=h
            y=engine['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,j['prompt'],branch=r)
        torch.cuda.synchronize()
        y.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
        put(part.with_suffix('.raw'),y)
        assert sum(1 for _ in stream(part))==r['passes']>0 and r['edits']==int(a=='D')
        t=y['token_ids']
        assert len(t)<=z['limit'] and len(t)+z['discarded']<=24576
        if src is not None:assert t[:z['rollback']]==base['token_ids'][:z['rollback']]
        y.update(j);y.update(sig=sig,arm=a,plan=z,trace_sha=digest(part),terminal=terminal(t),**{k:r[k] for k in ['passes','checks','changed','proposed','edits']})
        if g.exists():g.rename(O/'partial'/(g.name+str(time.time_ns())))
        part.replace(g);put(f,y)
        return check(j,a)
    base=run('base',dict(first=0,limit=24576,discarded=0))
    if not j['is_h17']:assert base['changed']==base['checks']==0
    _,g=paths(j,'base')
    z=choose(base['token_ids'],g) if j['is_h17'] else dict(first=0,reason='native',limit=24576,discarded=0)
    if z['first']:
        z['source_trace']=base['trace_sha']
        final=run('D',z,g)
    else:final=base
    t=final['token_ids'][:z['limit']]
    assert len(t)+z['discarded']<=24576
    a,c,s=grade(j,base['token_ids'])
    b,v,w=grade(j,t) if z['first'] else (a,c,s)
    row=dict(key=j['key'],id=j['id'],mode=j['mode'],arm=j['arm'],pilot=j['pilot'],difficulty=j['difficulty'],gold=j['gold'],answer=a,correct=c,status=s,final_answer=b,final_correct=v,final_status=w,replay=int(bool(z['first'])),loop_before=int(bool(base['terminal'])),loop_after=int(bool(terminal(t))),length_before=base['length'],length_after=len(t),source_sha=base['trace_sha'],final_sha=final['trace_sha'],checks=base['checks'],swaps=base['changed'],origin=base.get('origin','H45'),final_origin=final.get('origin','H45'),**z)
    put(F/(j['key']+'.json'),dict(sig=sig,row=row,text=tok.decode(t,skip_special_tokens=True),token_ids=t))
    stamp('Verified',j['key'],c,v,z['reason'])
def run_slot():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    assert u.startswith('GPU-') and torch.cuda.device_count()==1
    model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**conf).cuda().eval()
    gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    qm,params,ck=p.load_qumix()
    assert ck==cal and not getattr(model.config,'use_sliding_window',False)
    stamp('Loaded',u,torch.cuda.get_device_name())
    for j in jobs:
        f=F/(j['key']+'.json')
        if f.exists():continue
        lease=lock(Q/(j['key']+'.lock'))
        if lease is None:continue
        with lease:
            if f.exists():continue
            if shutil.disk_usage(O).free<5*2**30:raise RuntimeError('disk low')
            stamp('Starting',j['key'])
            solve(j,model,gen,qm,params)
cache={}
def report(final=False):
    rows=[]
    for j in jobs:
        f=F/(j['key']+'.json')
        if not f.exists():continue
        if f not in cache or final:
            x=read(f);r=x['row']
            assert x['sig']==sig and r['key']==j['key']
            b=check(j,'base');y=check(j,'D') if r['replay'] else b
            assert b['trace_sha']==r['source_sha'] and y['trace_sha']==r['final_sha']
            assert x['token_ids']==y['token_ids'][:r['limit']]
            cache[f]=r
        rows.append(cache[f])
    table('per_id.csv',rows)
    by={(r['id'],r['arm']):r for r in rows}
    lines=[f'Checked {len(rows)}/1005 | remaining {1005-len(rows)} | D replays {sum(x["replay"] for x in rows)}']
    for a in arms:
        v=[x for x in rows if x['arm']==a]
        lines.append(f'{a} {len(v)}/201 correct={sum(x["correct"] for x in v)} final={sum(x["final_correct"] for x in v)}')
    pairs=[];stats=[]
    for m in M:
        for i in sorted({x['id'] for x in rows}):
            x=by.get((i,m+'_control'));y=by.get((i,m+'_h17'))
            if x and y:pairs.append(dict(id=i,mode=m,pilot=x['pilot'],control=x['correct'],h17=y['correct'],hybrid=y['final_correct'],replay=y['replay'],delta=y['final_correct']-x['correct']))
    table('pairs.csv',pairs)
    if final:
        assert len(pairs)==402
        for scope,pilot_flag in [('primary',0),('all',None),('pilot',1)]:
            group=[]
            for m in M:
                v=[x for x in pairs if x['mode']==m and (pilot_flag is None or x['pilot']==pilot_flag)]
                w=sum(x['delta']==1 for x in v);l=sum(x['delta']==-1 for x in v);n=len(v);d=w+l
                prob=min(1.,2*sum(math.comb(d,i) for i in range(min(w,l)+1))/2**d)
                a=np.random.default_rng(20261225).multinomial(n,[w/n,l/n,(n-d)/n],50000)
                lo,hi=np.percentile((a[:,0]-a[:,1])*100/n,[2.5,97.5])
                group.append(dict(scope=scope,mode=m,n=n,control=sum(x['control'] for x in v),h17=sum(x['h17'] for x in v),hybrid=sum(x['hybrid'] for x in v),fixed=w,spoiled=l,delta_pp=(w-l)*100/n,p=prob,lo95=lo,hi95=hi))
            floor=0
            for i,r in enumerate(sorted(group,key=lambda x:x['p'])):
                floor=max(floor,min(1,r['p']*(2-i)));r['holm']=floor
                stats.append(r);lines.append(str(r))
        table('statistics.csv',stats)
        table('review.csv',[x for x in rows if x['status'] in ('manual','unparsed') or x['final_status'] in ('manual','unparsed')])
    s='\n'.join(lines)+'\n';write(O/'summary.txt',s.encode());stamp(s)
    if final:
        assert len(rows)==1005
        files=[O/n for n in ('plan.json','protocol.json','per_id.csv','summary.txt','judge.py','pairs.csv','reuse.csv','selection.csv','statistics.csv','h45.py','engine.py')]+list((O/'source').iterdir())+list(F.iterdir())+list(O.glob('review.csv'))
        files=sorted(f for f in files if f.is_file() and not f.name.endswith('.tmp'))
        write(O/'SHA256.txt',''.join(digest(f)+'  '+str(f.relative_to(O))+'\n' for f in files).encode())
        a=O/'h45.zip';temp=O/'h45.zip.tmp'
        if shutil.disk_usage(O).free<sum(f.stat().st_size for f in files)+2**30:raise RuntimeError('Low disk for ZIP, all results retained, resume later')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in files+[O/'SHA256.txt']:z.write(f,str(f.relative_to(O)),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temp) as z:assert z.testzip() is None
        temp.replace(a);write(O/'FINISHED',(digest(a)+'  h45.zip\n').encode());stamp('ZIP verified',a)
    return 1005-len(rows)


def cards():
    s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=25)
    return {i:(u,int(f)) for i,u,f,k in csv.reader(s.splitlines(),skipinitialspace=True) if i in '012346' and len(i)==1 and k=='Default' and f.isdigit() and int(f)>=57344}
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
    else:assert sys.argv[2] in list('012346') and os.environ['CUDA_VISIBLE_DEVICES']==sys.argv[3]
    init()
    setup()
    if role=='manage':reuse();manage()
    else:run_slot()
if __name__=='__main__':main()

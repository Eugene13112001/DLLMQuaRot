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

old=B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1'
F=O/'results'
def digest(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
H=B/'dream_h43_math500_h17_h34d_24576_v1'
ARCH='89465c8b6094ef28f5fa04939e5f34a9efff2e47e22877fe64262198defba3a8'
def oldrow(j):
    f=old/("%03d_qumix.json"%j['index'])
    x=read(f)
    for k in ('row','metrics','generation','result','record','output'):
        if isinstance(x.get(k),dict):x={**x[k],**x}
    assert (x['id'],x['gold'],x['prompt'],x['protocol_hash'])==(j['id'],j['gold'],j['prompt'],oldhash)
    t=next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if isinstance(x.get(k),list)),[])
    return x,t
def setup():
    global jobs,sig,metrics,refs,kept,oldhash
    sys.path.append(str(B/'dream_bitsieve_t3_aime90_292e63ee63fd/bundle/src'))
    from bitsieve_fastdllm.eval import metrics
    assert digest(H/'h43.zip')==ARCH
    with zipfile.ZipFile(H/'h43.zip') as z:
        def get(n):return json.loads(z.read(n).decode('utf-8-sig'))
        proto=get('protocol.json');plan=get('plan.json')
        assert z.read('engine.py')==(O/'engine.py').read_bytes()
        oldhash=sha(z.read('source/protocol.json'))
        assert digest(old/'protocol.json')==oldhash
        assert proto['cap']==24576 and proto['revision']==str(p.REV) and proto['cal']==cal
        assert proto['model']==str(p.MODEL)
        for f in [A/'probe.py',Path(metrics.__file__),p.KV/'policy.json',Path(p.kv.__file__),p.QM/'quant_runner_k4v4.py']:
            assert digest(f) in proto['files'].values(),f
        refs={x['key']:x for x in csv.DictReader(io.StringIO(z.read('per_id.csv').decode('utf-8-sig')))}
        assert len(refs)==len(plan)==1000
        if sys.argv[1]=='manage':
            for n in ('plan.json','protocol.json','per_id.csv','source/protocol.json'):
                freeze(O/'source'/('H43_'+n.replace('/','_')),z.read(n))
    audit=B/'math43audit_20261224_221225_iDhxXH'/'paired.csv'
    rows={x['id']:x for x in loadcsv(audit) if x['mode']==M[0]}
    assert len(rows)==500 and sum(int(x['baseline']) for x in rows.values())==398
    kept=[];jobs=[]
    for j in sorted(plan,key=lambda j:(M.index(j['mode']),j['index'])):
        k=j['key'];r=refs[k]
        assert r['id']==j['id'] and r['mode']==j['mode']
        if j['mode']==M[0]:
            a=rows[j['id']];x,t=oldrow(j)
            n=int(a['length']);c=int(a['baseline'])
            assert int(a['index'])==j['index'] and int(a['cap'])==16384
            assert not t or len(t)==n
            assert int(next(x[v] for v in ['correct','is_correct','accuracy','matched','ok'] if v in x))==c
            if n<16384:
                assert a['action']=='reuse_if_prefix_invariant' and x.get('eos',True)
                kept.append(result(j,c,n,'reuse',terminal(t) if t else '',-1,'',x.get('nfe','')))
                continue
            assert n==16384 and a['action']=='extend'
        jobs.append(j)
    assert len(kept)==488 and len(jobs)==512 and len({j['id'] for j in plan})==500
    if sys.argv[1]=='manage':
        freeze(O/'source'/'audit.csv',audit.read_bytes())
        freeze(O/'plan.json',enc(jobs))
    cfg=dict(dataset='MATH-500',revision=proto['revision'],model=proto['model'],cap=24576,block=32,threshold=.9,temperature=0,cal=cal,policy_sha256=digest(p.KV/'policy.json'),scorer_sha256=digest(metrics.__file__),h43=ARCH,arm='native_control',script=digest(O/'h44.py'),plan=sha(enc(jobs)),audit=digest(audit))
    freeze(O/'protocol.json',enc(cfg));sig=sha(enc(cfg))
    exec(compile((O/'engine.py').read_text(),'engine.py','exec'),engine)
    stamp('CPU verified H43. QuMix 488 conditional reuse + 12 reruns, dLLM-KVQ 500 native. No swaps or rewind.')
def result(j,c,n,kind,loop,diff,match,nfe):
    r=refs[j['key']]
    return dict(key=j['key'],id=j['id'],mode=j['mode'],correct=c,length=n,source=kind,loop_period=loop,first_diff=diff,prefix_match=match,nfe=nfe,h17=int(r['h17']),hybrid=int(r['hybrid']),delta_h17=int(r['h17'])-c,delta_hybrid=int(r['hybrid'])-c)
def stream(g):
    with gzip.open(g,'rt') as h:
        for line in h:yield json.loads(line)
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
        r=dict(name='control',start=-1,step=-1,changed=0,checks=0,passes=0,proposed=0,tokens_by_pos={},edits=0,ref=ref,plan=z,limit=z['limit'])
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
    base=run('native',dict(first=0,limit=24576,discarded=0))
    assert base['checks']==base['edits']==base['changed']==0
    t=base['token_ids'];text=tok.decode(t,skip_special_tokens=True)
    c=int(metrics.score_prediction('math500',text,[j['gold']]))
    diff=-1;match='';kind='new'
    if j['mode']==M[0]:
        x,u=oldrow(j);kind='rerun'
        if u:
            diff=next((a for a,v in enumerate(u) if a>=len(t) or v!=t[a]),-1)
            match='same' if diff<0 else 'DIFFERENT'
        else:match='UNVERIFIED'
    row=result(j,c,len(t),kind,base['terminal'],diff,match,base['nfe'])
    put(F/(j['key']+'.json'),dict(sig=sig,row=row,text=text,token_ids=t,trace_sha=base['trace_sha']))
    stamp('Verified',j['key'],c,match,diff)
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
    rows=list(kept)
    for j in jobs:
        f=F/(j['key']+'.json')
        if not f.exists():continue
        if f not in cache or final:
            x=read(f);r=x['row'];y=check(j,'native')
            assert x['sig']==sig and r['key']==j['key'] and r['id']==j['id']
            assert x['trace_sha']==y['trace_sha'] and x['token_ids']==y['token_ids']
            assert y['checks']==y['changed']==y['edits']==0
            cache[f]=r
        rows.append(cache[f])
    table('per_id.csv',rows)
    lines=[f'New verified {len(rows)-488}/512 | remaining {1000-len(rows)} | reuse 488 conditional on unchanged decoding']
    stats=[]
    for m in M:
        v=[x for x in rows if x['mode']==m]
        c=sum(x['correct'] for x in v)
        lines.append(f'{m} n={len(v)}/500 control={c} H17={sum(x["h17"] for x in v)} hybrid={sum(x["hybrid"] for x in v)}')
        if m==M[0]:
            e=[x for x in v if x['source']=='rerun']
            lines.append(f'QuMix 24K reruns {len(e)}/12 correct={sum(x["correct"] for x in e)} prefix matches={sum(x["prefix_match"]=="same" for x in e)} review='+str([x['id'] for x in e if x['prefix_match']!='same']))
            if len(e)==12 and not (O/'qumix_complete.csv').exists():table('qumix_complete.csv',v)
        if len(v)!=500:continue
        assert len({x['id'] for x in v})==500
        for arm in ('hybrid','h17'):
            w=sum(x[arm]>x['correct'] for x in v);l=sum(x[arm]<x['correct'] for x in v)
            d=w+l;pv=min(1.,2*sum(math.comb(d,i) for i in range(min(w,l)+1))/2**d)
            a=np.random.default_rng(20261225).multinomial(500,[w/500,l/500,(500-d)/500],50000)
            lo,hi=np.percentile((a[:,0]-a[:,1])/5,[2.5,97.5])
            stats.append(dict(mode=m,arm=arm,control=c,target=c+w-l,fixed=w,spoiled=l,delta_pp=(w-l)/5,lo95=lo,hi95=hi,p=pv))
    for arm in ('hybrid','h17'):
        floor=0
        for i,r in enumerate(sorted([a for a in stats if a['arm']==arm],key=lambda r:r['p'])):
            if len(rows)==1000:
                floor=max(floor,min(1,r['p']*(2-i)));r['holm2']=floor
            lines.append(str(r))
    table('statistics.csv',stats)
    lines.append('Exploratory paired exact McNemar, unadjusted bootstrap CI. Holm across two quantizers per endpoint once complete. Check prefix drift before pooling.')
    s='\n'.join(lines)+'\n';write(O/'summary.txt',s.encode());stamp(s)
    if final:
        assert len(rows)==1000
        files=[O/n for n in ('plan.json','protocol.json','per_id.csv','summary.txt','statistics.csv','h44.py','engine.py')]+list((O/'source').iterdir())+list(F.iterdir())
        files=sorted(f for f in files if f.is_file() and not f.name.endswith('.tmp'))
        write(O/'SHA256.txt',''.join(digest(f)+'  '+str(f.relative_to(O))+'\n' for f in files).encode())
        a=O/'h44.zip';temp=O/'h44.zip.tmp'
        if shutil.disk_usage(O).free<sum(f.stat().st_size for f in files)+2**30:raise RuntimeError('Low disk for ZIP, all results retained, resume later')
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            for f in files+[O/'SHA256.txt']:z.write(f,str(f.relative_to(O)),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temp) as z:assert z.testzip() is None
        temp.replace(a);write(O/'FINISHED',(digest(a)+'  h44.zip\n').encode());stamp('ZIP verified',a)
    return 1000-len(rows)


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
    if role=='manage':manage()
    else:run_slot()
if __name__=='__main__':main()


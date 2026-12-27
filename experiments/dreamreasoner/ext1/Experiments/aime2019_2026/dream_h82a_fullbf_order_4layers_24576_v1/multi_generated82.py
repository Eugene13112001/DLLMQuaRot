import os,sys,json,csv,gzip,hashlib,zipfile,math,time
import shutil,copy,tempfile,importlib,random,traceback
from pathlib import Path
from collections import Counter,defaultdict
from types import SimpleNamespace

O,A,R,H=map(Path,sys.argv[1:5])
action=sys.argv[5]
B=O.parent
G=2**30
Q='qumix_k4v4'
K='dllm_kvq_k4v4'
MODES=[Q,K]
SEED=82001
CAP=24576

def enc(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,
                      allow_nan=False).encode()

def sha(f):
    with f.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def read(f):
    return json.loads(f.read_bytes())

def put(f,b):
    t=f.with_name('.'+f.name+'.tmp')
    with t.open('wb') as s:
        s.write(b)
        s.flush()
        os.fsync(s.fileno())
    os.replace(t,f)

def freeze(f,b):
    if f.exists():
        assert f.read_bytes()==b,('Frozen file differs',str(f))
    else:
        put(f,b)

def guard(size=0):
    free=shutil.disk_usage(O).free
    if free < 20*G+size:
        raise RuntimeError('DISK_LOW_20_GIB')

def table(f,rows):
    if not rows:return
    t=f.with_name('.'+f.name+'.tmp')
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with t.open('w',encoding='utf-8-sig',newline='') as s:
        w=csv.DictWriter(s,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(t,f)

guard()

archive=R/'h35.zip'
finger=sha(archive)
assert finger=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253',finger
z=zipfile.ZipFile(archive)
manifest=json.loads(z.read('manifest.json'))

def get(name):
    x=z.read(name)
    assert digest(x)==manifest[name],name
    return x

print('H82-A CPU validation',time.ctime(),flush=True)
print('H35 SHA256',finger,flush=True)

assert (A/'probe.py').read_bytes()==get('source/probe.py')

sys.path.insert(0,str(A))
import probe as p
import torch

old=json.loads(get('protocol.json'))
assert old['cap']==24576 and old['block']==32
assert old['model']==str(p.MODEL)
assert old['revision']==str(p.REV)

policy=p.read(p.KV/'policy.json')
assert policy['v_bits']==4

cal=sha(p.QM/'calibration_k4v4.pt')
assert cal==read(B/'dream_omni30_k4v4_h17_h21_24576_v1'/'protocol.json')['cal']

source=H/'all_ids.csv'
rows=list(csv.DictReader(source.open(encoding='utf-8-sig')))

required={'ds','id','group','bf','bf_len',
          'Qnative','Qh17','Knative','Kh17'}

assert rows and required<=set(rows[0]),(
    'Unexpected H81 columns',list(rows[0]) if rows else []
)

def bit(x):
    if str(x).strip().lower() in ('1','1.0','true'):return 1
    if str(x).strip().lower() in ('0','0.0','false'):return 0
    return None

def number(x):
    try:return int(float(x))
    except:return -1

groups={
    (1,0,1):'A',
    (1,1,0):'B',
    (1,0,0):'C',
    (0,0,1):'D',
    (0,1,0):'E',
    (1,1,1):'F',
    (0,0,0):'G',
    (0,1,1):'H'
}

allowed={'aime83','pilot20','new181','math500','lcb175'}
records=[]
seen=set()

for x in rows:
    if x['group'] not in allowed:continue
    for prefix,m in [('Q',Q),('K',K)]:
        triple=(bit(x['bf']),bit(x[prefix+'native']),bit(x[prefix+'h17']))
        if triple not in groups:continue
        k=(x['ds'],x['id'],m)
        assert k not in seen,k
        seen.add(k)
        records.append(dict(
            ds=x['ds'],id=x['id'],mode=m,
            group=groups[triple],
            bf=triple[0],native=triple[1],h17=triple[2],
            bf_len=number(x['bf_len']),
            native_loop=bit(x.get(prefix+'native_terminal')),
            h17_loop=bit(x.get(prefix+'h17_terminal')),
            source_group=x['group'],
            question=x.get('question',x['id'])
        ))

counts=Counter(x['group'] for x in records)
print('H81 groups',dict(counts),flush=True)

assert counts==Counter(
    A=70,B=36,C=65,D=33,E=31,F=958,G=359,H=61
),('Unexpected H81 groups',dict(counts))

rng=random.Random(SEED)

targets=[x for x in records if x['group'] in 'ABCDE']
assert len(targets)==235
rng.shuffle(targets)

def domain(x):
    return 'omni' if x['ds'] in ('omni','omni201') else x['ds']

def band(x):
    n=x['bf_len']
    return -1 if n<0 else sum(n>=a for a in
        [2048,4096,8192,12288,16384])

def loop(x):
    return (x['native_loop'],x['h17_loop'])

controls=[]

for group in ('F','G'):
    pool=[x for x in records if x['group']==group]
    rng.shuffle(pool)
    refs=targets.copy()
    rng.shuffle(refs)
    for i in range(100):
        ref=refs[i]
        def distance(x):
            return (
                int(domain(x)!=domain(ref)),
                int(x['mode']!=ref['mode']),
                int(loop(x)!=loop(ref)),
                abs(band(x)-band(ref)),
                abs(x['bf_len']-ref['bf_len'])
            )
        best=min(pool,key=distance)
        pool.remove(best)
        controls.append(dict(best,
            matched_to=ref['ds']+'/'+ref['id']+'/'+ref['mode'],
            match_distance=list(distance(best))
        ))

selected=targets+controls
assert len(selected)==435
assert len({(x['ds'],x['id'],x['mode']) for x in selected})==435

idx={(x['ds'],x['id'],x['mode']):x for x in records}
selected_keys={(x['ds'],x['id'],x['mode']) for x in selected}
tasks=sorted({(x['ds'],x['id']) for x in selected})

def planfile(label,dirname):
    candidates=[
        H/(label+'_plan.json'),
        B/dirname/'plan.json',
        Path('/tmp')/('evgeniystep-dream-'+str(os.getuid())+'-v1')/dirname/'plan.json'
    ]
    for f in candidates:
        if f.is_file() and f.stat().st_size>0:
            print('Plan',label,f,flush=True)
            return read(f)
    raise FileNotFoundError(str(candidates))

omni=planfile('omni','dream_omni30_k4v4_h17_h21_24576_v1')
lcb=planfile('lcb','dream_h23_lcb_v6_175_k4v4_24576_v1')
mathplan=planfile('math','dream_h43_math500_h17_h34d_24576_v1')
omniplan=planfile('h45','dream_h45_omni201_k4v4_h17_h34d_24576_v1')

def lookup(v):
    out={}
    it=v.items() if isinstance(v,dict) else enumerate(v)
    for k,j in it:
        if not isinstance(j,dict):continue
        i=str(j.get('id',k))
        if 'prompt' in j:
            if i in out:assert out[i]==j['prompt'],i
            out[i]=j['prompt']
            if isinstance(v,dict):out[str(k)]=j['prompt']
    return out

prompts35=json.loads(get('source/prompts.json'))
maps={
    'omni':lookup(omni),
    'omni201':lookup(omniplan),
    'math':lookup(mathplan),
    'lcb':lookup(lcb)
}

def prompt(ds,i):
    if ds=='aime':
        f=p.KV/f'kvq_{i}.json'
        s=read(f)['meta']['prompt']
        assert s==prompts35[f'aime_{i}_{Q}']
        return s
    assert ds in maps,ds
    assert i in maps[ds],('Missing prompt',ds,i)
    return maps[ds][i]

jobs=[]
prompts={}

for ds,i in tasks:
    s=prompt(ds,i)
    assert isinstance(s,str) and len(s)>10
    uid=ds+'_'+digest(enc([ds,i]))[:20]
    prompts[uid]=s
    for mode in MODES:
        k=(ds,i,mode)
        ref=idx.get(k,{})
        jobs.append(dict(
            key=uid+'_'+mode,uid=uid,ds=ds,id=i,mode=mode,
            selected=int(k in selected_keys),
            group=ref.get('group','ungraded_counterpart'),
            bf=ref.get('bf'),native=ref.get('native'),
            h17=ref.get('h17'),bf_len=ref.get('bf_len'),
            prompt_sha256=digest(s.encode())
        ))

assert len(jobs)==2*len(tasks)
assert len({x['key'] for x in jobs})==len(jobs)
assert sum(x['selected'] for x in jobs)==435

rng.shuffle(jobs)
jobs.sort(key=lambda x:(
    x['group'] not in 'ABDE',
    x['group'] not in 'ABCDE'
))

freeze(O/'selected435.json',enc(selected))
freeze(O/'plan.json',enc(jobs))
freeze(O/'prompts.json',enc(prompts))
freeze(O/'source_all_ids.csv',source.read_bytes())
assert (O/'selected435.csv').is_file()
assert (O/'jobs.csv').is_file()

print('Selected cases',len(selected),flush=True)
print('Unique tasks',len(tasks),flush=True)
print('Actual generation jobs',len(jobs),flush=True)
print('Source cases by group',dict(Counter(x['group'] for x in selected)),flush=True)
print('Jobs by dataset/mode',dict(Counter((x['ds'],x['mode']) for x in jobs)),flush=True)

engine=get('source/engine.py').decode()

patches=[
    ('mirror=False','mirror=copy.deepcopy(cache)'),
    ('if kw["store_kv"]:',
     'if kw["store_kv"]:\n            native(block,**dict(kw,past_key_values=mirror))'),
    ('result=native(block,**qkw)',
     'result=collect_q(native,block,qkw)'),
    ('bf=probe32(native,block,qkw,branch["recent"])',
     'bf=native(block,**dict(kw,past_key_values=mirror)).logits'),
    ("row['chosen']=ch",
     "row['chosen']=ch\n    collect_row(row,run)"),
]

for before,after in patches:
    assert engine.count(before)==1,('Engine pattern',before)
    engine=engine.replace(before,after)

lines=engine.splitlines()
patched=[]
for line in lines:
    if 'branch["recent"]=' in line:
        if line.strip().startswith('if branch'):
            continue
        if patched and patched[-1].strip().startswith('if not obs and branch'):
            patched.pop()
        continue
    patched.append(line)
engine='\n'.join(patched)+'\n'

assert 'max_new_tokens=24576' in engine
assert 'confidence_threshold=.9' in engine
assert 'max(pr)<=.60' in engine
assert 'margin>=.01' in engine

compile(engine,'engine82.py','exec')
freeze(O/'engine82.py',engine.encode())

protocol=dict(
    experiment='H82-A Full BF16 position ranking',
    seed=SEED,cap=CAP,block=32,
    teacher='Full exact BF16 mirror on generated prefix',
    token_source='native K4V4',
    gate='H17: b>=32 single choice max<=.60 gap<=.02 margin>=.01',
    threshold=.9,
    layers='quarter,half,three-quarter,last decoder outputs',
    positions='Q top8 plus teacher winner, deterministic 10 percent all 32',
    hidden_dtype='little-endian bfloat16',
    hidden_layout='variable records [4,positions,width], byte offsets in trace',
    h35=finger,h81=sha(source),plan=digest(enc(jobs)),
    engine=digest(engine.encode()),script=sha(Path(__file__)),
    model=old['model'],revision=old['revision'],
    calibration=cal,policy=sha(p.KV/'policy.json'),
    torch=str(torch.__version__),
    disk_reserve_gib=20,excluded_gpu=7
)

freeze(O/'protocol.json',enc(protocol))
sig=digest(enc(protocol))

state={'active':False}

def attach(model,layers):
    handles=[]
    for i in layers:
        def save(module,args,out,i=i):
            if state['active']:
                v=out if torch.is_tensor(out) else out[0]
                assert v.shape==(1,32,width),(i,v.shape)
                assert v.dtype==torch.bfloat16
                assert i not in state['saved']
                state['saved'][i]=v[0].detach().clone()
        handles.append(model.model.layers[i].register_forward_hook(save))
    return handles

def collect_q(native,block,kw):
    state['saved']={}
    state['active']=True
    try:
        result=native(block,**kw)
    finally:
        state['active']=False
    assert len(state['saved'])==4
    return result

def collect_row(row,run):
    n=run['passes']
    row['n']=n
    row['capture']=None

    if n%128==0:
        guard()

    if 'local' not in row:return

    h=row['hidden']
    q=row['q'][0]
    bf=row['local']
    bp=row['local_probs']
    qp=row['probs']
    bt=row['local_tokens']
    qt=row['tokens']

    order=sorted(h,key=lambda k:(-qp[h.index(k)],k!=q,k))
    border=sorted(h,key=lambda k:(-bp[h.index(k)],k!=q,k))
    assert border[0]==bf

    pos=order[:8]
    if q not in pos:pos.append(q)
    if bf not in pos:pos.append(bf)

    uid=f"{state['key']}/{row['block']}/{row['step']}"
    full=int(digest(uid.encode())[:8],16)%10==0
    if full:pos=list(range(32))

    take=torch.stack([state['saved'][i][pos] for i in layers])
    assert tuple(take.shape)==(4,len(pos),width)
    assert torch.isfinite(take).all().item()

    raw=take.contiguous().cpu().view(torch.uint16).numpy().tobytes()
    assert len(raw)==4*len(pos)*width*2

    guard(len(raw)+1048576)
    f=state['bin']
    off=f.tell()
    f.write(raw)

    mixed=any(qt[h.index(k)]!=bt[h.index(k)] for k in {q,bf})
    changed=row['chosen']!=row['q']

    row.update(
        bf_order=border,
        q_order=order,
        bf_position=bf,
        bf_tokens=bt,
        bf_probs=bp,
        order_mismatch=bf!=q,
        accepted=changed,
        kind=('Mixed' if mixed else 'Pure') if bf!=q else 'Same',
        same_all_tokens=qt==bt,
        capture=dict(
            offset=off,bytes=len(raw),positions=pos,
            top8=order[:8],full32=full,
            index=state['captures']
        )
    )

    state['captures']+=1
    state['stats'][row['kind']]+=1
    if changed:state['stats']['accepted']+=1
    if full:state['stats']['full32']+=1

scope=dict(vars(p),p=p,math=math,json=json,
           SimpleNamespace=SimpleNamespace,copy=copy,
           collect_q=collect_q,collect_row=collect_row)

exec(compile(engine,'engine82.py','exec'),scope)

root=O/'results'
root.mkdir(exist_ok=True)

def verify(d,j):
    m=read(d/'meta.json')
    assert m['protocol']==sig and m['job']==j
    assert m['passes']>0
    assert m['length']<=CAP
    assert len(m['layers'])==4
    assert m['checks']==m['captures']
    assert (d/'hidden.bf16').stat().st_size==m['hidden_bytes']
    for name in ('hidden.bf16','trace.jsonl.gz','result.json'):
        assert sha(d/name)==m['sha256'][name],(j['key'],name)
    return m

done=[]
pending=[]

for j in jobs:
    d=root/j['key']
    if d.is_dir():
        done.append(read(d/'meta.json'))
    else:
        pending.append(j)

def original_report82():
    put(O/'index.json',enc(done))
    text=[
        f'H82-A Full-BF16 Rank | cap={CAP}',
        f'Selected 435 | unique tasks {len(tasks)}',
        f'Checked {len(done)}/{len(jobs)} | remaining {len(jobs)-len(done)}',
        f'Checks {sum(m["checks"] for m in done)}',
        f'Swaps {sum(m["changed"] for m in done)}',
        f'Hidden GiB {sum(m["hidden_bytes"] for m in done)/G:.3f}',
        f'Free disk GiB {shutil.disk_usage(O).free/G:.2f}',
        'GPU 7 EXCLUDED | reserve 20 GiB'
    ]
    for mode in MODES:
        v=[m for m in done if m['job']['mode']==mode]
        text.append(
            f'{mode} {len(v)}/{len(tasks)} '
            f'checks={sum(m["checks"] for m in v)} '
            f'swaps={sum(m["changed"] for m in v)} '
            f'Pure={sum(m["stats"].get("Pure",0) for m in v)} '
            f'Mixed={sum(m["stats"].get("Mixed",0) for m in v)}'
        )
    if done:
        avg=sum(m['hidden_bytes'] for m in done)/len(done)
        text.append(f'Projected hidden total GiB {avg*len(jobs)/G:.2f}')
        text.append('Projection is preliminary and depends on task lengths')
    text='\n'.join(text)+'\n'
    put(O/'summary.txt',text.encode())
    print(text,flush=True)
    table(O/'per_id.csv',[
        dict(**m['job'],length=m['length'],passes=m['passes'],
             checks=m['checks'],swaps=m['changed'],
             proposed=m['proposed'],hidden_bytes=m['hidden_bytes'],
             Pure=m['stats'].get('Pure',0),
             Mixed=m['stats'].get('Mixed',0),
             seconds=m['seconds'],gpu=m['gpu'])
        for m in done
    ])

def report():
    print('Worker local completed',len(done),'of',len(jobs),flush=True)

report()

if action=='check':
    print('CPU VALIDATION OK',sig,flush=True)
    sys.exit(0)

assert action=='run'
assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
assert torch.cuda.device_count()==1
assert sys.byteorder=='little'


def claim82(items):
    locks82=O/'job_locks'
    for job82 in items:
        guard()
        key82=job82['key']
        final82=root/key82

        if final82.is_dir():
            continue

        lock82=(locks82/(key82+'.lock')).open('a+b')

        try:
            try:
                fcntl.flock(
                    lock82.fileno(),
                    fcntl.LOCK_EX|fcntl.LOCK_NB
                )
            except BlockingIOError:
                continue

            if final82.is_dir():
                continue

            guard()

            print(
                'CLAIM',
                key82,
                'GPU',
                os.environ.get('H82_GPU_INDEX'),
                'PID',
                os.getpid(),
                flush=True
            )

            yield job82

            assert final82.is_dir(),key82

        finally:
            lock82.close()

if pending:
    guard()
    cfg=dict(revision=p.REV,trust_remote_code=True,
             local_files_only=True)

    tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
    model=p.AutoModelForCausalLM.from_pretrained(
        p.MODEL,dtype=torch.bfloat16,**cfg
    ).cuda().eval()

    gen=importlib.import_module(
        type(model).__module__.rsplit('.',1)[0]+'.generation_utils'
    )

    assert Path(gen.__file__).read_bytes()==get('source/generation_utils.py')

    qm,params,ck=p.load_qumix()
    assert ck==cal
    assert not getattr(model.config,'use_sliding_window',False)

    depth=len(model.model.layers)
    width=int(model.config.hidden_size)
    layers=[depth*i//4-1 for i in range(1,5)]

    assert min(layers)>=0 and len(set(layers))==4
    handles=attach(model,layers)

    print('MODEL READY',flush=True)
    print('GPU',os.environ['CUDA_VISIBLE_DEVICES'],
          'layers',layers,'hidden width',width,flush=True)

    for j in claim82(pending):
        guard()
        key=j['key']
        print('Starting',key,j['ds'],j['id'],j['mode'],
              'group',j['group'],flush=True)

        d=Path(tempfile.mkdtemp(prefix='.partial_'+key+'_',dir=root))
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        run=dict(
            name='h17',start=-1,step=-1,
            changed=0,checks=0,passes=0,proposed=0,
            tokens_by_pos={}
        )

        with (d/'hidden.bf16').open('xb') as f, \
             gzip.open(d/'trace.jsonl.gz','wt',
                       encoding='utf-8',compresslevel=2) as g:

            state.update(bin=f,key=key,captures=0,stats=Counter())
            run['trace']=g

            res=scope['replay'](
                model,tok,gen,
                dict(mode=j['mode'],query_offsets=[]),
                policy['policy'],qm,params,
                prompts[j['uid']],branch=run
            )

            assert len(res['token_ids'])==res['length']<=CAP
            assert run['passes']>0
            assert run['checks']==state['captures']

            f.flush()
            os.fsync(f.fileno())
            hidden_bytes=f.tell()

        guard()
        res['text']=tok.decode(res['token_ids'],skip_special_tokens=False)
        put(d/'result.json',enc(res))

        count=ix=offset=swaps=0
        with gzip.open(d/'trace.jsonl.gz','rt',encoding='utf-8') as s:
            for count,line in enumerate(s,1):
                x=json.loads(line)
                assert x['n']==count
                assert set(x['chosen'])<=set(x['hidden'])
                if x['capture'] is not None:
                    c=x['capture']
                    assert c['index']==ix and c['offset']==offset
                    assert c['bytes']==4*len(c['positions'])*width*2
                    assert x['bf_position'] in c['positions']
                    assert x['q'][0] in c['positions']
                    offset+=c['bytes']
                    ix+=1
                    swaps+=int(x['accepted'])

        assert (count,ix,offset,swaps)==(
            run['passes'],run['checks'],hidden_bytes,run['changed']
        )

        m=dict(
            job=j,protocol=sig,
            gpu=os.environ['CUDA_VISIBLE_DEVICES'],
            layers=layers,width=width,
            length=res['length'],passes=count,
            checks=ix,captures=ix,
            proposed=run['proposed'],changed=run['changed'],
            hidden_bytes=hidden_bytes,
            stats=dict(state['stats']),
            peak_gpu_gib=torch.cuda.max_memory_allocated()/G,
            seconds=time.monotonic()-start,
            sha256={f.name:sha(f) for f in d.iterdir()}
        )

        put(d/'meta.json',enc(m))
        verify(d,j)
        guard()
        d.rename(root/key)
        done.append(m)

        print('SAVED',key,'checks',ix,'swaps',swaps,
              'hidden MiB',round(hidden_bytes/2**20,2),
              'peak GPU GiB',round(m['peak_gpu_gib'],2),flush=True)

        report()
        state['saved']={}
        state['bin']=None
        del res,run
        import gc
        gc.collect()
        torch.cuda.empty_cache()

if True:
    print('Worker completed its available jobs',flush=True)
    sys.exit(0)
put(O/'FINISHED',enc(dict(
    protocol=sig,jobs=len(done),index=sha(O/'index.json'),
    completed=time.time()
)))
print('H82-A COMPLETE',O,flush=True)

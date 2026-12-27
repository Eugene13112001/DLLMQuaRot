import os,sys,json,gzip,time,shutil,importlib,zipfile,subprocess as sp,csv
from pathlib import Path

O=Path(__file__).resolve().parent
B=O.parent

D=B/'dream_omni30_k4v4_h17_h21_24576_v1'
H=B/'dream_h17_recent32_margin01_24576_v1'

sys.path.insert(0,str(D))
sys.dont_write_bytecode=True

import pilot as u

read,sha,put,freeze=u.read,u.sha,u.put,u.freeze

u.O=O

cfg=read(D/'protocol.json')

assert (
    cfg['cap'],cfg['block'],cfg['threshold']
)==(24576,32,.9)

for name in ['pilot.py','grade.py','engine.py','plan.json']:
    assert sha((D/name).read_bytes())==cfg['sha'][name],name
    freeze(O/('original_'+name),(D/name).read_bytes())

src=(D/'engine.py').read_text()

assert src.count('if margin>=.01:')==1
assert 'max_new_tokens=24576' in src

freeze(
    O/'engine.py',
    src.replace(
        'if margin>=.01:',
        'if margin>=.015:'
    ).encode()
)

for name in ['grade.py','plan.json']:
    freeze(O/'omni'/name,(D/name).read_bytes())

saved_argv_h24 = sys.argv
try:
    sys.argv = [saved_argv_h24[0], str(O)]
    u.init()
finally:
    sys.argv = saved_argv_h24

p=u.p

assert u.cal==cfg['cal']
assert p.REV==cfg['revision']

for f in [
    Path(p.__file__),
    p.QM/'quant_runner_k4v4.py'
]:
    assert sha(f.read_bytes())==cfg['sha']['source_'+f.name]
    freeze(O/('source_'+f.name),f.read_bytes())

M='qumix_k4v4'
arm=M+'_h24a'

plan=read(D/'plan.json')
assert len(plan)==30

ids=sorted(
    (set(range(63,90))|set(range(2007,2065)))
    -{2035,2036}
)

assert len(ids)==83

jobs=[]

for i,x in plan.items():
    jobs.append(
        ('omni',int(i),x['prompt'],D/f'{i}_{M}_h17.json')
    )

for i in ids:
    prompt=read(p.KV/f'kvq_{i}.json')['meta']['prompt']
    q=read(p.QM/f'qumix_{i}.json')

    assert q['prompt_sha256']==sha(prompt.encode())
    assert q['calibration_sha256']==u.cal

    plan['a'+str(i)]=dict(
        prompt=prompt,
        gold=q['accepted_answers'],
        after=q['after_think']
    )

    jobs.append(
        ('aime',i,prompt,H/f'{i}_{M}.json')
    )

freeze(
    O/'inputs.json',
    json.dumps(plan,sort_keys=True).encode()
)

sig=sha(
    b''.join(
        (O/n).read_bytes()
        for n in ['engine.py','inputs.json','run.py']
    )+(D/'protocol.json').read_bytes()
)

freeze(O/'signature.txt',sig.encode())

def dest(ds,i):
    return O/ds/f'{i}_{arm}.json'

def scan(f,d,t):

    tr=f.with_suffix('.jsonl.gz')

    assert sha(tr.read_bytes())==d['trace_sha'],f
    assert len(d['token_ids'])==d['length']<=24576,f

    seen={}
    checks=proposed=swaps=0
    split=0

    with gzip.open(tr,'rt') as z:
        for j,line in enumerate(z,1):

            x=json.loads(line)
            q=x['q']
            ch=x['chosen']
            h=x['hidden']

            expected=q

            if 'local' in x:
                checks+=1

                if x['local']!=q[0]:
                    proposed+=1

                    if x['margin']>=t:
                        expected=[x['local']]

                    if .01<=x['margin']<.015 and not split:
                        split=j

            assert ch==expected,(f,j)

            swaps+=int(ch!=q)

            for k in ch:
                pos=x['block']+k

                assert pos>=0 and pos not in seen

                seen[pos]=x['tokens'][h.index(k)]

    assert all(
        seen.get(k)==v
        for k,v in enumerate(d['token_ids'])
    ),f

    assert (
        j,checks,proposed,swaps
    )==tuple(
        d[k] for k in (
            'passes','checks','proposed','changed'
        )
    ),f

    return split

rows=[]
todo=[]

def save(ds,i,d,reuse,tr=None):

    f=dest(ds,i)
    target=f.with_suffix('.jsonl.gz')

    if tr is not None:

        if target.exists():
            target.rename(
                target.with_suffix('.old'+str(time.time_ns()))
            )

        if reuse:
            shutil.copyfile(tr,target)
        else:
            tr.replace(target)

        d.update(
            id=i,
            arm=arm,
            sig=sig,
            margin_threshold=.015,
            reused=reuse,
            budget=24576,
            trace_sha=sha(target.read_bytes()),
            trace=str(target),
            file=str(f)
        )

        if ds=='aime':
            a=plan['a'+str(i)]

            d['pred']=p.answer(
                u.tok.decode(
                    d['token_ids'],
                    skip_special_tokens=True
                ),
                a['after']
            )

            d['correct']=d['pred'] in a['gold']

    assert d['sig']==sig
    assert d['id']==i
    assert d['arm']==arm

    scan(f,d,.015)

    if tr is not None:
        put(f,d)

    rows.append(
        dict(
            dataset=ds,
            **{
                k:d.get(k,'')
                for k in (
                    'id','arm','length','nfe',
                    'checks','proposed','changed',
                    'reused','pred','correct',
                    'trace_sha','gpu','seconds'
                )
            }
        )
    )

def report():

    u.table('progress.csv',rows)

    s=[
        f'Checked {len(rows)}/113 | remaining {113-len(rows)}'
    ]

    for ds in ['aime','omni']:

        g=[x for x in rows if x['dataset']==ds]

        s.append(
            f"{ds} {len(g)} "
            f"reused={sum(x['reused'] for x in g)} "
            f"swaps={sum(x['changed'] for x in g)}"
        )

    s.append(
        'AIME correct '+
        str(sum(
            bool(x['correct'])
            for x in rows if x['dataset']=='aime'
        ))
    )

    u.write(
        O/'summary.txt',
        ('\n'.join(s)+'\n').encode()
    )

    print(*s,sep='\n')

print('H24-A CPU validation',flush=True)
print('QuMix K4/V4 | margin .015 | cap 24576')
print('AIME 83 | Omni-MATH 30')

sp.run(
    [str(u.V),'-I',str(O/'omni/grade.py'),'test'],
    check=True
)

sources=[]

for ds,i,prompt,old in jobs:

    f=dest(ds,i)

    if f.exists():
        save(ds,i,read(f),False)
        continue

    if old.exists():

        d=read(old)

        assert int(d['id'])==i

        if ds=='aime':
            assert d['mode']==M
            assert d['budget']==24576
        else:
            assert d['sig']==sha(
                (D/'protocol.json').read_bytes()
            )
            assert d['arm']==M+'_h17'

        split=scan(old,d,.01)

        sources.append(
            dict(
                dataset=ds,
                id=i,
                source=str(old),
                first_split=split,
                sha=sha(old.read_bytes())
            )
        )

        if not split:

            d['reused_from']=str(old)

            save(
                ds,i,d,True,
                old.with_suffix('.jsonl.gz')
            )

            print('Reused',ds,i,flush=True)
            continue

    elif ds=='aime':
        raise FileNotFoundError(old)

    todo.append((ds,i,prompt))

u.table(
    'sources_'+str(time.time_ns())+'.csv',
    sources
)

report()

print('Need new generations',len(todo))
print('GPU 7 EXCLUDED',flush=True)

if todo:

    def cards():

        s=sp.check_output(
            [
                'nvidia-smi',
                '--query-gpu=index,uuid,memory.free,compute_mode',
                '--format=csv,noheader,nounits'
            ],
            text=True,
            timeout=25
        )

        return sorted(
            [
                (int(mem),i,uuid)
                for i,uuid,mem,mode in csv.reader(
                    s.splitlines(),
                    skipinitialspace=True
                )
                if i in list('0123456')
                and mode=='Default'
                and mem.isdigit()
                and int(mem)>=57344
            ],
            reverse=True
        )

    def acquire():

        while True:
            try:
                if shutil.disk_usage(O).free>=5*2**30:

                    for _,i,uuid in cards():

                        lease=u.lock(u.L/(uuid+'.lock'))

                        if lease is None:
                            continue

                        if any(
                            (n,v)==(i,uuid)
                            for _,n,v in cards()
                        ):
                            return i,uuid,lease

                        lease.close()

            except (OSError,sp.SubprocessError) as err:
                print(err)

            u.stamp(
                'Waiting GPU 0-6 Default 56 GiB, disk 5 GiB'
            )

            time.sleep(45)

    if len(sys.argv)==1:

        idx,uuid,lease=acquire()

        u.stamp('GPU',idx,uuid)

        os.environ['CUDA_VISIBLE_DEVICES']=uuid

        for fd in (9,lease.fileno()):
            os.set_inheritable(fd,True)

        os.execv(
            sys.executable,
            [
                sys.executable,
                '-P','-u',__file__,idx
            ]
        )

    uuid=os.environ['CUDA_VISIBLE_DEVICES']

    assert sys.argv[1] in list('0123456')
    assert uuid.startswith('GPU-')

    torch=u.torch

    assert torch.cuda.device_count()==1

    model=p.AutoModelForCausalLM.from_pretrained(
        p.MODEL,
        dtype=torch.bfloat16,
        **u.conf
    ).cuda().eval()

    gen=importlib.import_module(
        type(model).__module__.rsplit('.',1)[0]
        +'.generation_utils'
    )

    qm,params,ck=p.load_qumix()

    assert ck==u.cal
    assert not getattr(
        model.config,'use_sliding_window',False
    )

    for ds,i,prompt in todo:

        assert shutil.disk_usage(O).free>=5*2**30

        f=dest(ds,i)

        part=f.with_suffix(
            '.'+str(time.time_ns())+'.part'
        )

        u.stamp('Starting',ds,i)

        run=dict(
            name='h17',
            start=-1,
            step=-1,
            checks=0,
            proposed=0,
            changed=0,
            passes=0,
            tokens_by_pos={}
        )

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start=time.monotonic()

        with gzip.open(
            part,'wt',compresslevel=2
        ) as stream:

            run['trace']=stream

            d=u.engine['replay'](
                model,
                u.tok,
                gen,
                dict(mode=M,query_offsets=[]),
                u.policy['policy'],
                qm,
                params,
                prompt,
                branch=run
            )

        torch.cuda.synchronize()

        d.update(
            seconds=time.monotonic()-start,
            gpu=uuid,
            peak_bytes=torch.cuda.max_memory_allocated(),
            text=u.tok.decode(
                d['token_ids'],
                skip_special_tokens=True
            ),
            raw_text=u.tok.decode(
                d['token_ids'],
                skip_special_tokens=False
            ),
            **{
                k:run[k] for k in (
                    'first','passes','checks',
                    'changed','proposed'
                )
            }
        )

        save(ds,i,d,False,part)

        report()

assert len(rows)==113

u.table(
    'omni/progress.csv',
    [
        {
            k:r[k] for k in (
                'id','arm','length','nfe'
            )
        }
        for r in rows if r['dataset']=='omni'
    ]
)

sp.run(
    [
        str(u.V),'-I',
        str(O/'omni/grade.py'),'all'
    ],
    check=True
)

graded={
    int(x['id']):x
    for x in u.loadcsv(O/'omni/per_id.csv')
}

assert len(graded)==30

for r in rows:

    if r['dataset']=='omni':

        g=graded[r['id']]

        r.update(
            pred=g['answer'],
            correct=int(g['correct']),
            grade_status=g['grade_status']
        )

u.table('per_id.csv',rows)

u.write(
    O/'summary.txt',
    (O/'summary.txt').read_bytes()
    +(O/'omni/summary.txt').read_bytes()
)

with zipfile.ZipFile(
    O/'archive.tmp','w',zipfile.ZIP_DEFLATED
) as z:

    for f in O.rglob('*'):

        if f.is_file() and f.suffix in (
            '.json','.gz','.txt','.csv','.py','.log'
        ):
            z.write(f,f.relative_to(O))

with zipfile.ZipFile(O/'archive.tmp') as z:
    assert z.testzip() is None

(O/'archive.tmp').replace(O/'h24a.zip')

u.write(O/'FINISHED',b'113/113\n')

print('COMPLETE',O/'h24a.zip')

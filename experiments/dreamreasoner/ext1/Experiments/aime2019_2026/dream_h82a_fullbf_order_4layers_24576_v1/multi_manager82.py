import os,sys,time,json,csv,hashlib,shutil
import subprocess,signal,fcntl,traceback,tempfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter

O,A,R,H,L=map(Path,sys.argv[1:6])
PY=sys.executable
G=2**30
RESERVE=20*G
ALLOWED=(3,4,5,6,7)
MIN_FREE=48*1024
ROOT=O/'results'
LOGS=O/'multi_logs'
MSK=timezone(timedelta(hours=3))

jobs=json.loads((O/'plan.json').read_bytes())
protocol=json.loads((O/'protocol.json').read_bytes())
sig=hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest()

assert len(jobs)==610
assert len({j['key'] for j in jobs})==610
assert len({j['uid'] for j in jobs})==305
assert sum(j['selected'] for j in jobs)==435
assert protocol['cap']==24576
assert protocol['disk_reserve_gib']==20
assert protocol['excluded_gpu']==7

workers={}
cooldown={}
verified={}
queue_lock=None
stop_requested=False

def log(*args):
    print(
        datetime.now(MSK).strftime('%d.%m %H:%M:%S МСК'),
        *args,flush=True
    )

def free():
    return shutil.disk_usage(O).free

def guard():
    if free()<RESERVE:
        raise RuntimeError('DISK_LOW_20_GIB')

def sha(f):
    with f.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()

def read(f):
    return json.loads(f.read_bytes())

def enc(x):
    return json.dumps(
        x,ensure_ascii=False,sort_keys=True,allow_nan=False
    ).encode()

def atomic(f,b):
    t=f.with_name('.'+f.name+'.manager.tmp')
    with t.open('wb') as s:
        s.write(b)
        s.flush()
        os.fsync(s.fileno())
    os.replace(t,f)

def write_table(f,rows):
    if not rows:return
    t=f.with_name('.'+f.name+'.manager.tmp')
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with t.open('w',encoding='utf-8-sig',newline='') as s:
        w=csv.DictWriter(s,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(t,f)

def command(pid):
    try:
        p=Path('/proc')/str(pid)
        if p.stat().st_uid!=os.getuid():
            return []
        return [
            x.decode(errors='replace')
            for x in (p/'cmdline').read_bytes().split(b'\0')
            if x
        ]
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        return []

def old_workers():
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        pid=int(p.name)
        args=command(pid)
        if (
            str(O/'h82.py') in args and
            str(O) in args and
            'run' in args
        ):
            found.append(pid)
    return found

def try_queue_lock():
    global queue_lock
    if queue_lock is None:
        queue_lock=(O/'queue.lock').open('a+b')
    try:
        fcntl.flock(
            queue_lock.fileno(),
            fcntl.LOCK_EX|fcntl.LOCK_NB
        )
        return True
    except BlockingIOError:
        return False

def verify(j):
    k=j['key']
    d=ROOT/k
    if not d.is_dir():return None

    if k in verified:
        return verified[k]

    m=read(d/'meta.json')
    assert m['job']==j,k
    assert m['protocol']==sig,k
    assert m['passes']>0,k
    assert m['checks']==m['captures'],k
    assert 0<=m['length']<=24576,k
    assert len(m['layers'])==4,k
    assert m['width']==4096,k
    assert (d/'hidden.bf16').stat().st_size==m['hidden_bytes'],k

    for name in ['result.json','trace.jsonl.gz','hidden.bf16']:
        guard()
        assert sha(d/name)==m['sha256'][name],(k,name)

    verified[k]=m
    return m

def scan():
    done=[]
    for j in jobs:
        m=verify(j)
        if m is not None:done.append(m)
    return done

def summary(done):
    guard()
    atomic(O/'index.json',enc(done))

    n=len(done)
    pairs=Counter(m['job']['uid'] for m in done)
    total_bytes=sum(m['hidden_bytes'] for m in done)

    msg=[
        'H82-A Full BF16 | MULTI GPU 3,4,5,6,7',
        f'Checked {n}/610 | remaining {610-n}',
        f'Complete pairs {sum(v==2 for v in pairs.values())}/305',
        f'Active GPUs {sorted(workers)}',
        f'Checks {sum(m["checks"] for m in done)}',
        f'Swaps {sum(m["changed"] for m in done)}',
        f'Hidden GiB {total_bytes/G:.3f}',
        f'Free disk GiB {free()/G:.2f}',
        'Reserve 20 GiB | GPU 7 ALLOWED'
    ]

    for mode in ('qumix_k4v4','dllm_kvq_k4v4'):
        v=[m for m in done if m['job']['mode']==mode]
        msg.append(
            f'{mode} {len(v)}/305 '
            f'checks={sum(m["checks"] for m in v)} '
            f'swaps={sum(m["changed"] for m in v)} '
            f'Pure={sum(m["stats"].get("Pure",0) for m in v)} '
            f'Mixed={sum(m["stats"].get("Mixed",0) for m in v)}'
        )

    if n:
        msg.append(f'Projected hidden total GiB {total_bytes/G/n*610:.2f}')

    out='\n'.join(msg)+'\n'
    atomic(O/'summary.txt',out.encode())

    write_table(O/'per_id.csv',[
        dict(
            **m['job'],
            length=m['length'],
            passes=m['passes'],
            checks=m['checks'],
            swaps=m['changed'],
            proposed=m['proposed'],
            hidden_bytes=m['hidden_bytes'],
            Pure=m['stats'].get('Pure',0),
            Mixed=m['stats'].get('Mixed',0),
            seconds=m['seconds'],
            gpu=m['gpu']
        ) for m in done
    ])

    log(
        f'Checked {n}/610',
        'remaining',610-n,
        'GPUs',sorted(workers),
        'free GiB',round(free()/G,2)
    )

def gpu_info():
    try:
        data=subprocess.check_output(
            [
                'nvidia-smi',
                '--query-gpu=index,uuid,memory.free,compute_mode',
                '--format=csv,noheader,nounits'
            ],
            text=True,timeout=25
        )
        result={}
        for row in csv.reader(data.splitlines()):
            i,u,m,c=[x.strip() for x in row]
            if int(i) in ALLOWED:
                result[int(i)]=(u,int(m),c)
        return result
    except Exception as e:
        log('GPU query failed',repr(e))
        return {}

def start(i,info):
    guard()
    assert i in ALLOWED

    u,mem,mode=info

    if mode!='Default' or mem<MIN_FREE:return
    if not u.startswith('GPU-'):return

    lk=(L/(u+'.lock')).open('a+b')

    try:
        fcntl.flock(lk.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lk.close()
        return

    try:
        current=gpu_info().get(i)

        if (
            not current or
            current[0]!=u or
            current[1]<MIN_FREE or
            current[2]!='Default'
        ):
            lk.close()
            return

        guard()

        env=os.environ.copy()
        env['CUDA_VISIBLE_DEVICES']=u
        env['H82_GPU_INDEX']=str(i)

        f=LOGS/f'gpu{i}_{time.time_ns()}.log'

        with f.open('xb') as stream:
            child=subprocess.Popen(
                [
                    PY,'-P','-u',str(O/'multi_worker82.py'),
                    str(O),str(A),str(R),str(H),'run'
                ],
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
                pass_fds=(lk.fileno(),queue_lock.fileno(),7)
            )

        workers[i]=dict(
            child=child,lock=lk,log=f,uuid=u
        )

        log(
            'START GPU',i,
            'PID',child.pid,
            'free MiB',current[1],
            'log',f
        )

    except BaseException:
        lk.close()
        raise

def stop_children():
    for i,w in list(workers.items()):
        p=w['child']
        if p.poll() is None:
            log('Stopping H82 worker',i,p.pid)
            try:
                os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass

    for i,w in list(workers.items()):
        p=w['child']
        try:
            p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        w['lock'].close()
        workers.pop(i,None)

def stop_signal(signum,frame):
    global stop_requested
    stop_requested=True

signal.signal(signal.SIGTERM,stop_signal)
signal.signal(signal.SIGINT,stop_signal)

def transition():
    log('Preparing safe handover from original single-GPU queue')

    if try_queue_lock():
        assert not old_workers(),'Unexpected original worker'
        log('Old queue inactive. Exclusive lock acquired')
        return

    old=old_workers()

    if len(old)!=1:
        raise RuntimeError(
            'Original queue locked but exactly one original worker was not found. '
            'No processes stopped. Inspect original queue.'
        )

    pid=old[0]
    args=command(pid)
    assert str(O/'h82.py') in args
    assert args[-1]=='run'

    if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
        raise RuntimeError('pidfd support required for safe handover')

    fd=os.pidfd_open(pid)

    try:
        assert command(pid)==args

        baseline={j['key'] for j in jobs if (ROOT/j['key']).is_dir()}

        log(
            'Original worker PID',pid,
            'completed',len(baseline),
            'waiting for next atomic result publication'
        )

        lastlog=0
        while True:
            guard()

            if stop_requested:
                raise RuntimeError('Cancelled before handover')

            if (O/'FINISHED').exists():
                log('Original queue completed')
                sys.exit(0)

            if try_queue_lock():
                log('Original worker exited independently')
                return

            existing={
                p.name for p in ROOT.iterdir()
                if not p.name.startswith('.') and p.is_dir()
            }

            new=existing-baseline

            if new:
                log('Published result',sorted(new))

                if command(pid)!=args:
                    log('Original PID has changed, no signal sent')
                    break

                signal.pidfd_send_signal(fd,signal.SIGSTOP)
                log('Original worker paused after result publication')

                try:
                    for j in jobs:
                        if j['key'] in new:
                            verify(j)

                    log('New result SHA256 verified')

                except BaseException:
                    try:
                        signal.pidfd_send_signal(fd,signal.SIGCONT)
                    except ProcessLookupError:
                        pass
                    raise

                try:
                    signal.pidfd_send_signal(fd,signal.SIGTERM)
                    signal.pidfd_send_signal(fd,signal.SIGCONT)
                except ProcessLookupError:
                    pass

                log('Original H82 worker termination requested')
                break

            if not command(pid):
                log('Original process exited')
                break

            if time.time()-lastlog>=60:
                log('Waiting for current generation to finish')
                lastlog=time.time()

            time.sleep(.25)

        for _ in range(120):
            guard()
            if try_queue_lock():
                assert not old_workers()
                log('Original queue released lock. Handover complete')
                return
            time.sleep(1)

        raise RuntimeError(
            'Original queue lock still held. No parallel workers started.'
        )

    finally:
        os.close(fd)

def main():
    guard()

    log('H82 MULTI-GPU manager PID',os.getpid())
    log('Allowed GPUs',ALLOWED,'GPU 7 ALLOWED')
    log('Disk reserve 20 GiB')
    log('Checking existing completed results')

    before=scan()
    log('Verified original results',len(before))

    if len(before)==610:
        log('Already complete')
        return

    transition()

    guard()

    done=scan()
    summary(done)

    log('READY FOR MULTI-GPU DISTRIBUTION')

    lastscan=0
    lastgpu=0
    lastcount=-1

    while True:
        guard()

        if stop_requested:
            log('Manager stop requested')
            return

        for i,w in list(workers.items()):
            child=w['child']
            rc=child.poll()

            if rc is None:continue

            w['lock'].close()
            workers.pop(i,None)

            with w['log'].open('rb') as f:
                f.seek(max(0,w['log'].stat().st_size-20000))
                text=f.read().decode(errors='replace')

            log('GPU',i,'worker exit',rc)
            print('\n'.join(text.splitlines()[-12:]),flush=True)

            low=text.lower()

            if 'disk_low_20_gib' in low or 'no space left on device' in low:
                raise RuntimeError('DISK_LOW_20_GIB')

            if any(x in low for x in (
                'cuda out of memory',
                'outofmemoryerror',
                'devices are busy'
            )):
                cooldown[i]=time.time()+1800
                log('GPU',i,'OOM, retry in 30 minutes')
                continue

            if rc!=0:
                raise RuntimeError(
                    'Unexpected worker failure. Inspect '+str(w['log'])
                )

            cooldown[i]=time.time()+120

        if time.time()-lastscan>=15:
            done=scan()

            if len(done)!=lastcount or time.time()-lastscan>=60:
                summary(done)
                lastcount=len(done)

            lastscan=time.time()

            if len(done)==610:
                summary(done)
                atomic(O/'FINISHED',enc(dict(
                    protocol=sig,
                    jobs=610,
                    index=sha(O/'index.json'),
                    completed=time.time(),
                    manager='multi_gpu_3_4_5_6_7'
                )))
                log('COMPLETE 610/610')
                return

        if time.time()-lastgpu>=45:
            info=gpu_info()

            remaining=sum(
                not (ROOT/j['key']).is_dir() for j in jobs
            )

            for i in ALLOWED:
                if i in workers:continue
                if len(workers)>=remaining:break
                if time.time()<cooldown.get(i,0):continue
                if i not in info:continue
                start(i,info[i])

            log('Active GPU',sorted(workers),
                'free disk GiB',round(free()/G,2))

            lastgpu=time.time()

        time.sleep(1)

try:
    main()
except BaseException:
    traceback.print_exc()
    raise
finally:
    stop_children()
    if queue_lock is not None:
        queue_lock.close()
    log('Manager finished. Published results preserved.')

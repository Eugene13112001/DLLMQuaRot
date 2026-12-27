import os,sys,time,fcntl,signal,subprocess as sp,hashlib,json,csv,shutil,re
from pathlib import Path
O,A,R,L=map(Path,sys.argv[1:5])
F=O/'worker.py'
B=O.parent/'dream_low4_bfrank_24576_v1'
W=O/'parallel36'
raw=F.read_text()
assert hashlib.sha256((raw.rstrip()+'\n').encode()).hexdigest()=='0885894011e7c60860b5e12924dfefa19e58b6fa10d93b688a06622146169ecc','Unexpected H20 worker'
def mod(a,b):
    global raw
    assert raw.count(a)==1,a
    raw=raw.replace(a,b)
mod("(O/'recent_replay.py').write_text(src)","assert (O/'recent_replay.py').read_text()==src")
mod("(O/'plan.csv').write_bytes(plan)","assert (O/'plan.csv').read_bytes()==plan")
mod("write(O/'protocol.json',dict(","assert json.loads((O/'protocol.json').read_text())==dict(")
mod("paired table. Grouping by BF16 length is descriptive.'))","paired table. Grouping by BF16 length is descriptive.')")
mod("        derive(job)","        raise RuntimeError('missing derived trace')")
mod('def report():','''def report():
    if dry:return
    with lock(W/'report.lock',True):
        seen={x['file'] for x in rows}
        for j in jobs:
            if str(j[4]) not in seen and j[4].is_file():
                rows.append(verified(j))
        rows.sort(key=lambda x:(x['id'],x['mode'],x['arm']))
        original_report()
def original_report():''')
mod('for job in jobs:\n    c,item,prompt,key,dest,tr,base=job\n    if dest.exists():continue','''def claim_jobs():
    for j in jobs:
        dest,tr=j[4:6]
        if dest.exists():continue
        lease=lock(W/(dest.name+'.lock'))
        if lease is None:continue
        with lease:
            if dest.exists():continue
            if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
            for stale in (tr,tr.with_suffix('.part'),dest.with_suffix('.json.tmp')):
                if stale.exists():
                    stale.rename(W/(stale.name+'.orphan.'+str(time.time_ns())))
            yield j
for job in claim_jobs():
    c,item,prompt,key,dest,tr,base=job''')
raw=raw[:raw.index('assert len(rows)==len(jobs)==332')]
code=compile(raw,str(F),'exec')
def lock(f,wait=False):
    h=f.open('a+')
    try:fcntl.flock(h,fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        h.close()
        return None
    return h
if sys.argv[5] in ('dry','slot'):
    dry=sys.argv[5]=='dry'
    sys.argv=[str(F),str(O),str(A),str(R),'check' if dry else 'run']
    exec(code,dict(__file__=str(F),__name__='__main__',lock=lock,W=W,dry=dry))
    sys.exit(0)
def log(*a):print(time.strftime('%F %T %z'),*a,flush=True)
plan=list(csv.DictReader((O/'plan.csv').read_text(encoding='utf-8-sig').splitlines()))
files={O/f"{x['id']}_{x['mode']}_{x['arm']}.json" for x in plan}
assert len(files)==332
def left():return sum(not f.is_file() for f in files)
def done():
    if (O/'FINISHED').exists():
        assert not left() and (O/'h20.zip').stat().st_size
        log('COMPLETE',O/'h20.zip')
        sys.exit(0)
def space():return shutil.disk_usage(O).free>=5*2**30
cmd=[sys.executable,'-P','-u',__file__,*sys.argv[1:5]]
done()
log('Read-only CPU validation')
sp.run(cmd+['dry'],check=True)
allowed3=False
def cards():
    global allowed3
    if not allowed3 and (B/'FINISHED').is_file():
        data=json.loads((B/'FINISHED').read_text())
        assert data['verified']==356 and data['extended']==54
        with (B/'low_rank_24576.zip').open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==data['sha256']
        allowed3=True
        log('Low-4 and BF-rank verified, GPU 3 enabled')
    s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=25)
    return {int(i):(u,int(m)) for i,u,m,k in csv.reader(s.splitlines(),skipinitialspace=True)
            if i in ('3','4','5','6') and k=='Default' and m.isdigit() and (i!='3' or allowed3)}
def reserve(i,info):
    if i not in info:return
    uuid,mem=info[i]
    if mem<65536:return
    h=lock(L/(uuid+'.lock'))
    if h is None:return
    u,m=cards().get(i,('',0))
    if uuid==u and m>=65536:return h,uuid
    h.close()
def old():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            argv=(proc/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            if argv[1:]!=['-P','-u',str(F),str(O),str(A),str(R),'run']:continue
            if not (proc/'exe').samefile(sys.executable):continue
            env=(proc/'environ').read_bytes().split(b'\0')
            if b'CUDA_VISIBLE_DEVICES=GPU-8a81a780-cddb-5b47-490f-871873b601ec' not in env:continue
            path=(proc/'fd/1').resolve()
            if path.parent==O and path.match('attempt_*.log'):return int(proc.name),path
        except (OSError,ValueError):continue
def current(path):
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-8192))
        matches=re.findall(rb'^Starting (\S+\.json)\s*$',f.read(),re.M)
    return O/matches[-1].decode() if matches else None
held={}
q=None
while q is None:
    done()
    q=lock(O/'queue.lock')
    if q is not None:break
    target=old()
    if target and space() and left()>1:
        pid,path=target
        info=cards()
        for i in [3,5,4]:
            z=reserve(i,info)
            if z:
                held[i]=z
                break
        if held:
            fd=os.pidfd_open(pid)
            task=current(path)
            if task in files and not task.exists() and old()==target:
                log('Waiting for atomic save on GPU 6',pid,task.name,'reserved',i)
                import select
                checked=time.monotonic()
                while not task.exists() and not select.select([fd],[],[],0.005)[0]:
                    if time.monotonic()-checked>=15:
                        if cards().get(i,('',0))[1]<65536 or not space():
                            held.pop(i)[0].close()
                            break
                        checked=time.monotonic()
                if held and task.is_file() and current(path)==task and space():
                    meta=json.loads(task.read_text())
                    assert meta['trace_sha']==hashlib.sha256(task.with_suffix('.jsonl.gz').read_bytes()).hexdigest()
                    if left() and current(path)==task:
                        log('Saved',task.name,'switching queue',pid)
                        try:signal.pidfd_send_signal(fd,signal.SIGTERM)
                        except ProcessLookupError:pass
                        os.close(fd)
                        q=lock(O/'queue.lock',True)
                        break
            os.close(fd)
            for handle,_ in held.values():handle.close()
            held.clear()
    log('Single queue still active, waiting for another GPU or disk',left())
    time.sleep(45)
done()
assert not old()
log('Exclusive H20 queue acquired')
native=[sys.executable,'-P','-u',str(F),str(O),str(A),str(R)]
def native_run(mode):
    sp.run(native+[mode],check=True,pass_fds=(q.fileno(),))
while not space():log('Waiting for 5 GiB');time.sleep(60)
native_run('check')
live={}
retry={}
while True:
    for i,(p,path) in list(live.items()):
        rc=p.poll()
        if rc is None:continue
        del live[i]
        log('Exit',i,rc,path)
        if rc:
            tail=path.read_text(errors='replace')[-1800:]
            log(tail)
            if not re.search('out of memory|OutOfMemoryError|Less than 2 GiB|No space left|devices are busy',tail,re.I):
                raise RuntimeError('Inspect '+str(path))
            retry[i]=time.time()+900
    n=left()
    if not n and not live:break
    if n>len(live) and len(live)<3 and space():
        info=cards()
        for i in dict.fromkeys([6,*held,3,5,4]):
            if len(live)>=min(3,n):break
            if i in live or retry.get(i,0)>time.time():continue
            z=held.pop(i,None) or reserve(i,info)
            if z is None:continue
            if info.get(i,('',0))[1]<65536:
                z[0].close()
                continue
            h,u=z
            path=O/f'attempt_multi_gpu{i}_{time.time_ns()}.log'
            with h,path.open('x') as out:
                p=sp.Popen(cmd+['slot'],stdout=out,stderr=sp.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=u),pass_fds=(q.fileno(),h.fileno()))
            live[i]=(p,path)
            log('GPU',i,'PID',p.pid,path)
    for handle,_ in held.values():handle.close()
    held.clear()
    log('Remaining',n,'active GPUs',sorted(live))
    time.sleep(45)
while not space():log('Waiting for archive space');time.sleep(60)
assert left()==0
native_run('run')
done()

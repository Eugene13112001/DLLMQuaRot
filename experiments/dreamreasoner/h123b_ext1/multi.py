"""H123-B ext1 expansion. Run from DLLMQuaRot with the original worker installed."""
import csv
import gzip
import hashlib
import importlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve()
RUN = HERE.parent
LOCKS = Path.home()/'.cache/dream_aime/gpu_locks'
PIN = {
    'worker.py':'71e47aaa65db4373d9e7604858f93501fff997354c6c9995e6a5a8e635680a05',
    'queue.sh':'15ab09093222fc61a5930559b06b4e6097b9b3f5addd8c459d4c3347c7de6650',
    'plan.json':'953f641a095086b83444190af758fa146e614e212ee1dba71005004c1634ba40',
}
DEVICES = (3, 4, 5, 6)


def log(*args):
    print(time.strftime('%FT%T%z'), *args, flush=True)


def locked(f):
    import fcntl
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def space(root):
    if shutil.disk_usage(root).free < 20 * 2**30:
        log('Disk reserve 20 GiB reached')
        raise SystemExit(75)


def original(o):
    for name, digest in PIN.items():
        data = (o/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, ('Unexpected H123-B file', name)
    w = types.ModuleType('worker')
    w.__file__ = str(o/'worker.py')
    exec(compile((o/'worker.py').read_bytes(), w.__file__, 'exec'), vars(w))
    return w


def gpu_list():
    cmd = ['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode,name',
           '--format=csv,noheader,nounits']
    data = subprocess.check_output(cmd, text=True, timeout=15)
    result = []
    for row in csv.reader(data.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        i, uuid, mem, mode, name = (s.strip() for s in row)
        if i not in ('3','4','5','6') or mode != 'Default' or 'H200' not in name:
            continue
        if mem.isdigit() and int(mem) >= 40960 and re.fullmatch(r'GPU-[a-fA-F0-9-]+', uuid):
            result.append((int(mem), int(i), uuid))
    return sorted(result, reverse=True)


def cmdline(p):
    return [os.fsdecode(x) for x in (p/'cmdline').read_bytes().split(b'\0') if x]


def legacy(p, o):
    """Match only the pinned Python GPU worker and its exact bash parent."""
    args = cmdline(p)
    if args[1:] != ['-B','-P','-u',str(o/'worker.py'),str(o),'run']:
        return None
    if not os.path.samefile(p/'exe', sys.executable) or p.stat().st_uid != os.getuid():
        return None
    parent = Path('/proc')/(p/'stat').read_text().rsplit(')',1)[1].split()[1]
    pa = cmdline(parent)
    if not pa or Path(pa[0]).name != 'bash' or len(pa)!=5 or pa[1]!=str(o/'queue.sh') or pa[3:]!=[str(o),str(LOCKS)] or not os.path.samefile(pa[2],sys.executable):
        return None
    if not (parent/'fd/9').samefile(o/'queue.lock') or not (p/'fd/9').samefile(o/'queue.lock'):
        return None
    out = (p/'fd/1').resolve(strict=True)
    if out.parent == o and re.fullmatch(r'gpu[3-6]_\w+\.log', out.name):
        return out
    return None


def last_start(out):
    with out.open('rb') as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size-16384))
        lines = f.read().splitlines()
    for line in reversed(lines):
        match = re.search(rb' Start \S+ (?:qumix|dllm_kvq)_k4v4 (m\d{3}_[BCE]|m\d{3} [BCE]) (\.partial_\w+)$', line)
        if match:
            return match[1].decode().replace(' ','_'), match[2].decode()


def stop_at_boundary(pid, valid, o, out, validate):
    """Do not interrupt an active generation. If already on the next one, let it finish."""
    fd = os.pidfd_open(pid)
    p = Path('/proc')/str(pid)
    try:
        if valid() != out:
            return False
        signal.pidfd_send_signal(fd, 0)
        pair = last_start(out)
        if not pair:
            return False
        name, partial = pair
        end = o/'results'/name/'DONE'
        if end.exists():
            return False
        log('Waiting for atomic publication',name,'from legacy PID',pid)
        tick = 0
        while not end.exists():
            if time.monotonic() >= tick:
                space(o)
                if valid() != out or last_start(out) != pair:
                    return False
                tick = time.monotonic()+3
            time.sleep(.005)
        # Pin the process identity and check its log again while the worker is paused.
        try:
            signal.pidfd_send_signal(fd, signal.SIGSTOP)
            for _ in range(250):
                if (p/'stat').read_text().rsplit(')',1)[1].split()[0] == 'T':
                    break
                time.sleep(.004)
            else:
                return False
            if valid() != out or last_start(out) != pair or (o/'results'/partial).exists():
                return False
            validate(name)
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            log('Saved and verified',name,'retiring single GPU worker')
            return True
        finally:
            try:
                signal.pidfd_send_signal(fd, signal.SIGCONT)
            except ProcessLookupError:
                pass
    finally:
        os.close(fd)


def handover(w, jobs, queue):
    o = w.O
    lookup = {j['fid']:j for j in jobs}

    def validate(name):
        fid, arm = name.split('_')
        assert w.audited(lookup[fid],arm)['kind'] == 'generated'

    tick = 0
    while not locked(queue):
        space(o)
        if (o/'FINISHED').is_file():
            time.sleep(2)
            continue
        candidates = []
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():
                continue
            try:
                if p.stat().st_uid == os.getuid():
                    out = legacy(p,o)
                    if out:
                        candidates.append((p,out))
            except (FileNotFoundError,PermissionError,ProcessLookupError):
                continue
        assert len(candidates) <= 1, 'Multiple legacy workers found. No signals sent.'
        if candidates:
            p, out = candidates[0]
            try:
                if stop_at_boundary(int(p.name),lambda:legacy(p,o),o,out,validate):
                    for _ in range(120):
                        if locked(queue):
                            return
                        time.sleep(1)
                    raise RuntimeError('Legacy queue.lock still held. Refusing concurrent launch.')
            except (FileNotFoundError,ProcessLookupError):
                pass
        if time.monotonic() >= tick:
            log('Waiting for original queue or next generation boundary',candidates)
            tick = time.monotonic()+60
        time.sleep(2)


def complete(w, job):
    return all((w.target(job,a)/'DONE').is_file() for a in 'BCE')


def work(w, jobs, process, lock_fn=locked):
    # Recheck under the fork lock. The B writer owns C and E for this fork too.
    for j in jobs:
        w.guard()
        if (RUN/'DRAIN').exists():
            return
        if complete(w,j):
            continue
        fid = j['fid']
        with (w.O/'multi_locks'/(fid+'.lock')).open('a+b') as lease:
            if not lock_fn(lease) or complete(w,j):
                continue
            local = {}
            for arm in 'ABCE':
                w.guard()
                if (RUN/'DRAIN').exists():
                    return
                m = w.audited(j,arm)
                if m is None:
                    assert arm != 'A'
                    base = {'C':'B','E':'A'}.get(arm)
                    ref = local.get((fid,base))
                    if ref and ref['original'] == ref['natural']:
                        w.alias(j,arm,base,local)
                    else:
                        process(j,arm)
                    m = w.audited(j,arm)
                    assert m
                    log('Published',fid,arm,m['kind'],m['seconds'])
                local[fid,arm] = m


def start_gpu(w, jobs):
    w.rt = w.read(w.O/'runtime115.json')
    w.prompts = w.read(w.O/'prompts.json')
    w.ids = w.read(w.O/'prompt_ids.json')
    w.load()
    import transformers
    torch, p = w.torch, w.p
    assert str(torch.__version__)==w.rt['torch'] and transformers.__version__==w.rt['transformers']
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
    cfg = dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
    tok = w.tok = p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
    for tag, text in w.prompts.items():
        assert tok(text,add_special_tokens=False).input_ids == w.ids[tag], ('prompt drift',tag)
    model = p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
    gen = importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
    assert Path(gen.__file__).read_bytes() == (w.O/'generation_utils.py.txt').read_bytes()
    qm,params,ck = p.load_qumix()
    assert ck == w.pr['calibration'] and not getattr(model.config,'use_sliding_window',False)

    def process(j,arm):
        tm = time.monotonic()
        d, r = w.temp(),w.start(j,arm)
        log('Start',j['uid'],j['mode'],j['fid'],arm,d.name)
        with gzip.open(d/'trace.jsonl.gz','wb',compresslevel=2) as g:
            r['trace'] = g
            res = w.scope['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),
                                    w.policy['policy'],qm,params,w.prompts[j['tag']],branch=r)
        assert 'lock' in r and r['changed']==int(arm in 'BC') and r['lock']['forced']==(arm in 'CE')
        assert res['length']==len(res['token_ids'])<=w.CAP
        w.guard()
        w.save(d,j,arm,r['passes'],res,r['lock'],'generated',time.monotonic()-tm)

    work(w,jobs,process)

def spawn(i,uuid,w,leases):
    logfile = RUN/f'gpu{i}_{time.time_ns()}.log'
    with logfile.open('xb') as f:
        proc = subprocess.Popen([sys.executable,'-B','-P','-u',str(HERE),str(w.O),'gpu',str(i)],
                                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),
                                pass_fds=tuple(x.fileno() for x in leases))
    log('Started GPU',i,uuid,'PID',proc.pid,logfile)
    return proc


def scan(w,jobs,done):
    before = len(done)
    for j in jobs:
        for a in 'BCE':
            k = j['fid'],a
            if k not in done:
                m = w.audited(j,a)
                if m is None:
                    if a == 'B':
                        break
                    continue
                done[k] = m
    if len(done)!=before:
        w.report(jobs,done)
    return sum(any((j['fid'],a) not in done for a in 'BCE') for j in jobs)


def manage(w,jobs,leases,done):
    live, cooldown = {}, {}
    next_query = next_log = 0
    try:
        while True:
            w.guard()
            now = time.monotonic()
            for i,(child,uuid) in list(live.items()):
                rc = child.poll()
                if rc is None:
                    continue
                del live[i]
                log('GPU',i,'exit',rc)
                if rc == 76:
                    cooldown[uuid] = now+300
                    log('OOM on GPU',i,'cooldown 300 s. Retry unpublished work only.')
                elif rc:
                    raise SystemExit(75 if rc==75 else 1)
            left = scan(w,jobs,done)
            if not live and not left:
                break
            if len(live)<min(4,left) and now>=next_query:
                next_query = now+30
                try:
                    options = gpu_list()
                except (OSError,subprocess.SubprocessError) as exc:
                    options = []
                    log('GPU discovery failed, retry later',exc)
                for mem,i,uuid in options:
                    if len(live)>=min(4,left):
                        break
                    if i in live or now<cooldown.get(uuid,0):
                        continue
                    with (LOCKS/(uuid+'.lock')).open('a+b') as gpu:
                        if not locked(gpu):
                            continue
                        w.guard()
                        log('Eligible',i,mem,'MiB')
                        live[i] = spawn(i,uuid,w,leases+[gpu]),uuid
            if now>=next_log:
                log('Worker GPUs',sorted(live),'slots',len(done),'/768, unfinished forks',left,
                    'disk GiB',round(shutil.disk_usage(w.O).free/2**30,2))
                next_log=now+45
            time.sleep(3)
    finally:
        if live:
            log('Draining other workers. No new claims.')
            (RUN/'DRAIN').touch()
            for proc,_ in live.values():
                proc.wait()
    assert len(done)==768



def rehearse():
    """Exercise Linux handover on our own disposable child before touching the real queue."""
    with tempfile.TemporaryDirectory(dir=RUN) as temp:
        o=Path(temp)
        (o/'results').mkdir()
        out=o/'mock.log'
        probe = """import os,time,sys
from pathlib import Path
o=Path(sys.argv[1])
print('Start test/0 qumix_k4v4 m000 B .partial_demo',flush=True)
while not (o/'go').exists():time.sleep(.01)
time.sleep(.25)
f=o/'results/m000_B'
f.mkdir()
(f/'DONE').write_text('ok')
time.sleep(10)
"""
        with out.open('wb') as f, (o/'l').open('a+b') as a, (o/'l').open('a+b') as b:
            assert locked(a) and not locked(b)
            with subprocess.Popen([sys.executable,'-I','-c',probe,str(o)],stdout=f) as child:
                try:
                    for _ in range(250):
                        if last_start(out):
                            break
                        time.sleep(.02)
                    assert last_start(out)==('m000_B','.partial_demo')
                    (o/'go').touch()
                    seen=[]
                    assert stop_at_boundary(child.pid,lambda:out,o,out,seen.append)
                    assert child.wait(timeout=5)==-signal.SIGTERM and seen==['m000_B']
                finally:
                    if child.poll() is None:
                        child.kill()
        log('Linux rehearsal OK. Locks and PID handover verified on test child.')

def main():
    import getpass
    import socket
    assert __debug__ and socket.gethostname().split('.')[0]=='ext1' and getpass.getuser()=='evgeniystep'
    o,role = Path(sys.argv[1]),sys.argv[2]
    base = Path.cwd()/'out/aime2019_2026'
    assert o == base/'dream_h123b_matched24_24576_v1' and RUN.parent==o
    assert not (o/'results').is_symlink() and (o/'results').is_dir()
    assert role in ('manage','gpu')
    w = original(o)
    if role=='gpu':
        assert int(sys.argv[3]) in DEVICES
        jobs = w.setup()
        assert (o/'READY').read_text()==w.proto
        # GPU children never write global reports. DRAIN is checked at publication boundaries.
        try:
            start_gpu(w,jobs)
        except Exception as exc:
            if type(exc).__name__=='OutOfMemoryError' or re.search(
                    r'CUDA out of memory|cudaErrorMemoryAllocation|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED',
                    str(exc),re.I):
                traceback.print_exc()
                raise SystemExit(76)
            raise
        return
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    with (o/'multi.lock').open('a+b') as multi,(o/'queue.lock').open('a+b') as queue:
        if not locked(multi):
            log('H123-B parallel manager already active')
            return
        if (o/'FINISHED').exists():
            assert (o/'FINISHED').read_text().strip()==w.digest(o/'h123b.zip')+'  h123b.zip'
            log('Already complete')
            return
        assert hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal')
        w.guard()
        jobs=w.setup()
        assert (o/'READY').read_text()==w.proto
        assert w.digest(w.FULL)==w.FULL_SHA and (o/'parent.sha256').is_file()
        assert w.digest(base/'dream_h35_bf_audit_24576_v1/h35.zip')==w.pr['h35']
        # Read-only audit before handing over. No alias generation or report writer yet.
        saved={}
        for j in jobs:
            for a in 'ABCE':
                m=w.audited(j,a)
                if m:
                    saved[j['fid'],a]=m
            assert (j['fid'],'A') in saved
        log('Verified original results',len(saved),'of 768. H200 3-6, 40 GiB, disk reserve 20 GiB')
        rehearse()
        handover(w,jobs,queue)
        if (o/'FINISHED').exists():
            assert (o/'FINISHED').read_text().strip()==w.digest(o/'h123b.zip')+'  h123b.zip'
            return
        w.guard()
        log('Exclusive queue lock acquired')
        (o/'multi_locks').mkdir(exist_ok=True)
        LOCKS.mkdir(exist_ok=True,parents=True)
        backup=RUN/'before'
        backup.mkdir()
        for f in ('per_id.csv','pairs.csv','summary.txt','protocol.json','plan.json','worker.py','queue.sh'):
            if (o/f).exists():
                shutil.copyfile(o/f,backup/f)
        done=w.resume(jobs)
        assert all(done[k]==m for k,m in saved.items())
        log('Resume verified, original rows unchanged',len(saved))
        manage(w,jobs,[multi,queue],done)
        log('All GPUs released. Revalidating 768 results and packaging with the original worker.')
        w.execute('prepare')
        assert (o/'FINISHED').read_text().strip()==w.digest(o/'h123b.zip')+'  h123b.zip'
        log('COMPLETE',o/'h123b.zip')


if __name__=='__main__':
    main()

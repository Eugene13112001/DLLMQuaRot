"""In-place GPU 3/4 dispatcher for the frozen H180 A/B release on ext1.

Put this file in the installed result root. Run with the original venv:
python -I -B -u parallel34.py manage [waiting-queue-pid]
"""
import fcntl
import gzip
import hashlib
import json
import os
import pwd
import re
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent
REPO = Path.home() / 'quantization/DLLMQuaRot'
LOCKS = Path.home() / '.cache/dream_aime/gpu_locks'
PY = sys.executable
GPUS = (3, 4)
PACKAGE = '650162bce0b05f1632b279cc319c0e2664117c9e43dc1313602b11b3f80e7b6a'
MANIFEST = '457df54b2d4ded7dbff30538076cd0306650efe515435108c2dc17069dd51b97'


def log(*args):
    print(time.strftime('%FT%TZ', time.gmtime()), *args, flush=True)


def lock(path):
    f = path.open('ab')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def release_old(pid):
    # Freeze only the identified idle queue, never a GPU process.
    proc = Path('/proc') / str(pid)
    fd = os.pidfd_open(pid)
    try:
        assert proc.stat().st_uid == os.getuid()
        args = (proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
        assert args == ['bash', str(ROOT/'queue.sh'), PY, str(ROOT), str(LOCKS)], args[:2]
        assert any(p.resolve() == ROOT/'queue.lock' for p in (proc/'fd').iterdir())
        signal.pidfd_send_signal(fd, signal.SIGSTOP)
        try:
            for _ in range(50):
                if '\nState:\tT' in (proc/'status').read_text():
                    break
                time.sleep(.02)
            else:
                raise RuntimeError('Queue did not pause')
            children = (proc/f'task/{pid}/children').read_text().split()
            if len(children) != 1 or (Path('/proc')/children[0]/'cmdline').read_bytes() != b'sleep\x0045\x00':
                raise RuntimeError('Old queue not idle, leaving intact')
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            signal.pidfd_send_signal(fd, signal.SIGCONT)
        log('Retired waiting queue', pid, 'waiting for inherited lock')
    finally:
        os.close(fd)


def acquire(pid):
    owner = lock(ROOT/'queue.lock')
    if owner is None and pid:
        release_old(int(pid))
        for _ in range(120):
            time.sleep(.5)
            owner = lock(ROOT/'queue.lock')
            if owner:
                break
    if owner is None:
        sys.exit('Queue already active')
    return owner


def release_api():
    # Reuse the installed release's validation, schema and checksum reader.
    assert __debug__ and (ROOT/'package.sha256').read_text().strip() == PACKAGE
    manifest = (ROOT/'manifest.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST
    for name in ('run.py', 'worker.py', 'measure.py'):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == json.loads(manifest)[name]
    source = (ROOT/'run.py').read_text()
    prefix, sep, _ = source.partition("for k in jobs:\n    if (dest/")
    assert sep
    saved = sys.argv
    ns = {'__file__': str(ROOT/'run.py'), '__name__': 'h180'}
    try:
        sys.argv = [ns['__file__'], str(ROOT), 'parallel']
        exec(compile(prefix, ns['__file__'], 'exec'), ns)
    finally:
        sys.argv = saved
    return SimpleNamespace(**ns)


def environment():
    b = ROOT.parent
    env = os.environ.copy()
    for name in ('PYTHONOPTIMIZE', 'PYTHONHOME'):
        env.pop(name, None)
    paths = [b/'dream_kvq4_trace_dreamreasoner_aime90_v1/src',
             b/'dream_star_kvq_paper_v2_9e7d697bfa96/python_deps', REPO,
             b/'dream_qumix_decodecal64x512_g128_b32_aime8_v2',
             b/'dream_qumix_b32_t09_g16384_holdout7_v1']
    env.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', TOKENIZERS_PARALLELISM='false',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONPATH=os.pathsep.join(map(str, paths)))
    return env


def card(g):
    assert g in GPUS
    line = sp.check_output(['nvidia-smi', '-i', str(g),
        '--query-gpu=index,uuid,memory.free,compute_mode,name',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    idx, uid, free, mode, name = map(str.strip, line.split(','))
    assert idx == str(g) and uid.startswith('GPU-') and 'H200' in name
    return uid, int(free) if mode == 'Default' and free.isdigit() else 0


def recover(r, k):
    # A crash can leave a complete atomic payload before its commit marker.
    payload = r.file(k).read_bytes()
    body = json.loads(gzip.decompress(payload))
    meta = body['meta']
    assert meta['package'] == PACKAGE and meta['job'] == k
    assert meta['input_sha'] == r.jobs[k]['input_sha'] and meta['mode'] == r.jobs[k]['mode']
    assert meta['status'] == body['status'] in ('PASS', 'REVIEW')
    assert set(body['rows']) == {'_'.join(row) for row in r.grid}
    meta['sha256'] = hashlib.sha256(payload).hexdigest()
    r.w.atomic(r.dest/(k+'.done'), r.w.encode(meta))
    log('Recovered', k)
    r.read(k)


def compute(r, g, rt, measure, k):
    a = r.jobs[k]
    r.w.disk(ROOT)
    start = time.monotonic()
    log('START', k, a['mode'], a['position_start'], 'GPU', g)
    out = measure.run(rt, a, ROOT, r.grid, r.spec['thresholds'])
    meta = dict(job=k, uid=a['uid'], mode=a['mode'], pilot=a['pilot'], fold=a['fold'],
                depth=a['depth'], package=PACKAGE, input_sha=a['input_sha'], gpu=rt.env['gpu'],
                status=out['status'], violations=sum(m['measured_violation'] for m in out['rows'].values()),
                seconds=round(time.monotonic()-start, 3))
    payload = gzip.compress(r.compact(dict(meta=meta, **out)), compresslevel=2, mtime=0)
    r.w.disk(ROOT, len(payload))
    assert not r.file(k).exists() and not (r.dest/(k+'.done')).exists()
    r.w.atomic(r.file(k), payload)
    meta['sha256'] = hashlib.sha256(payload).hexdigest()
    r.w.atomic(r.dest/(k+'.done'), r.w.encode(meta))
    log('COMMIT', k, r.read(k)['status'], meta['seconds'])


def process(r, g, work):
    for pilot in (True, False):
        if not pilot:
            while not (ROOT/'PILOT').exists():
                r.w.disk(ROOT)
                time.sleep(1)
        pending = [k for k, a in r.jobs.items() if a['pilot'] == pilot]
        while pending:
            busy = []
            for k in pending:
                marker = r.dest/(k+'.done')
                if marker.exists():
                    continue
                guard = lock(ROOT/'claims34'/(k+'.lock'))
                if guard is None:
                    busy.append(k)
                    continue
                with guard:
                    if marker.exists():
                        continue
                    if r.file(k).exists():
                        recover(r, k)
                    else:
                        work(k)
            pending = busy
            if pending:
                time.sleep(.5)


def smoke(r):
    """Run competing CPU workers in a private temporary directory."""
    global ROOT
    original = ROOT
    with tempfile.TemporaryDirectory() as tmp:
        ROOT = Path(tmp)
        try:
            (ROOT/'claims34').mkdir()
            (ROOT/'PILOT').touch()
            jobs = dict(list(r.jobs.items())[:80])
            first, second = list(jobs)[:2]
            fake = SimpleNamespace(dest=ROOT, jobs=jobs, w=r.w, grid=r.grid,
                                   file=lambda k: ROOT/(k+'.json.gz'), read=lambda k: None)
            (ROOT/(first+'.done')).write_text('existing')
            meta = dict(job=second, mode=jobs[second]['mode'], input_sha=jobs[second]['input_sha'],
                        package=PACKAGE, status='PASS')
            fake.file(second).write_bytes(gzip.compress(r.compact(dict(
                meta=meta, status='PASS', rows={'_'.join(row): {} for row in r.grid}))))
            children = []
            for g in GPUS:
                pid = os.fork()
                if not pid:
                    def work(k):
                        with (ROOT/(k+'.start')).open('x') as out:
                            out.write(str(g))
                        time.sleep(.01)
                        (ROOT/(k+'.done')).touch()
                    try:
                        process(fake, g, work)
                    except BaseException:
                        import traceback
                        traceback.print_exc()
                        os._exit(1)
                    os._exit(0)
                children.append(pid)
            statuses = [os.waitpid(pid, 0)[1] for pid in children]
            assert statuses == [0, 0] and len(list(ROOT.glob('*.done'))) == 80
            assert (ROOT/(first+'.done')).read_text() == 'existing'
            assert json.loads((ROOT/(second+'.done')).read_bytes())['sha256'] == r.w.sha(fake.file(second))
            counts = Counter(p.read_text() for p in ROOT.glob('*.start'))
            assert sum(counts.values()) == 78 and len(counts) == 2
            log('Smoke OK: 1 reused, 1 recovered, 78 unique', counts)
        finally:
            ROOT = original


def worker(r, g):
    assert g in GPUS and os.environ['CUDA_VISIBLE_DEVICES'] == card(g)[0]
    import torch, measure
    with torch.inference_mode():
        rt = r.w.load(ROOT, True)
        r.w.atomic(ROOT/f'environment_{time.time_ns()}.json', r.w.encode(rt.env))
        process(r, g, lambda k: compute(r, g, rt, measure, k))


def start_worker(g, owner, env):
    uid, free = card(g)
    if free < 40960:
        return None
    gpu = lock(LOCKS/(uid+'.lock'))
    if not gpu:
        return None
    with gpu:
        uid2, free = card(g)
        if uid2 != uid or free < 40960:
            return None
        path = ROOT/f'gpu{g}_dual34_{time.time_ns()}.log'
        with path.open('xb') as f:
            p = sp.Popen([PY, '-B', '-P', '-u', str(SCRIPT), 'worker', str(g)],
                         env=dict(env, CUDA_VISIBLE_DEVICES=uid), stdout=f, stderr=sp.STDOUT,
                         pass_fds=(owner.fileno(), gpu.fileno()))
        log('GPU', g, uid, 'free MiB', free, 'PID', p.pid, path.name)
        return p, path


def refresh(r):
    n = len(r.data)
    for file in r.dest.glob('*.done'):
        k = file.stem
        if k not in r.data:
            r.data[k] = r.read(k)
    if len(r.data) != n or not n:
        if n or len(r.data) or not (ROOT/'summary.txt').exists():
            r.progress()
    if not (ROOT/'PILOT').exists() and len(r.data) >= 40:
        pilot = [k for k, a in r.jobs.items() if a['pilot']]
        if all(k in r.data for k in pilot):
            counts = Counter(r.data[k]['mode'] for k in pilot if r.data[k]['status'] == 'PASS')
            log('Pilot PASS', counts)
            if min(counts['K'], counts['Q']) == 0:
                sys.exit('Pilot failed for a mode')
            r.w.atomic(ROOT/'PILOT', r.w.encode(counts))


def schedule(r, owner, env):
    active, retries, ready = {}, Counter(), Counter()
    disabled = set()
    (ROOT/'claims34').mkdir(exist_ok=True)
    try:
        while True:
            r.w.disk(ROOT)
            for g, (p, path) in list(active.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del active[g]
                log('GPU', g, 'exit', rc)
                if rc == 75:
                    sys.exit(75)
                if rc:
                    tail = path.read_text(errors='replace')[-4096:]
                    log(tail[-1200:])
                    if re.search('out of memory|cudaErrorMemoryAllocation|OutOfMemoryError', tail, re.I) and retries[g] < 6:
                        retries[g] += 1
                        ready[g] = time.monotonic()+300
                        log('GPU', g, 'OOM retry', retries[g], '/6 in 300s')
                    else:
                        disabled.add(g)
            refresh(r)
            if len(r.data) == len(r.jobs):
                if not active:
                    return
            else:
                if len(disabled) == len(GPUS):
                    sys.exit('No surviving workers')
                for g in GPUS:
                    if g in active or g in disabled or time.monotonic() < ready[g]:
                        continue
                    ready[g] = time.monotonic()+30
                    try:
                        item = start_worker(g, owner, env)
                    except (sp.SubprocessError, OSError) as exc:
                        log('Retry GPU', g, exc)
                        continue
                    if item:
                        active[g] = item
                    else:
                        log('Waiting GPU', g, '40 GiB and UUID lock')
            time.sleep(2)
    finally:
        for p, _ in active.values():
            if p.poll() is None:
                p.terminate()
        for p, _ in active.values():
            p.wait()


def main():
    os.umask(0o077)
    assert socket.gethostname().split('.')[0] == 'ext1' and pwd.getpwuid(os.getuid()).pw_name == 'evgeniystep'
    assert ROOT == (REPO/'out/aime2019_2026/dream_h180_ab_gpu7_v1').resolve()
    os.chdir(REPO)
    if sys.argv[1] == 'worker':
        return worker(release_api(), int(sys.argv[2]))
    assert sys.argv[1] in ('check', 'manage')
    guard = lock(ROOT/'parallel34.lock')
    if not guard:
        sys.exit('Dispatcher already active')
    env = environment()
    r = release_api()
    if (ROOT/'FINISHED').exists():
        sys.exit('Already finished')
    for g in GPUS:
        log('GPU', g, card(g))
    cmd = [PY, '-B', '-P', '-u', str(ROOT/'run.py'), str(ROOT)]
    sp.run(cmd+['check'], env=env, check=True)
    smoke(r)
    if sys.argv[1] == 'check':
        return
    with acquire(sys.argv[2] if len(sys.argv) > 2 else None) as owner:
        log('GPU 3+4, 40960 MiB, no utilization limit, disk reserve 20 GiB')
        sp.run(cmd+['prepare'], env=env, check=True, pass_fds=(owner.fileno(),))
        schedule(r, owner, env)
        r.w.atomic(ROOT/'COLLECTED', str(len(r.data))+'\n')
        sp.run(cmd+['finish'], env=env, check=True, pass_fds=(owner.fileno(),))
        log('FINISHED', (ROOT/'FINISHED').read_text().strip())


if __name__ == '__main__':
    main()

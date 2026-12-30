(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || exit 1
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
o="$b/dream_h162_attention_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
[[ -x "$py" && -s "$o/worker.py" && -f "$o/queue.lock" && -d "$o/results" && ! -L "$o" ]] || exit 1
if [[ -f "$o/FINISHED" ]]; then cat "$o/summary.txt"; exit 0; fi
exec 8>>"$o/dual36.lock"
flock -n 8 || { echo "H162 parallel supervisor already active"; cat "$o/summary.txt" || true; exit 0; }
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
df -hP "$o"
d=$(mktemp -d "$o/dual36_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
cat > "$d/dual.py" <<'H162DUAL'
"""H162: exclusive single-to-dual handover and one outstanding job per GPU."""
import fcntl, hashlib, json, os, re, shutil, signal, subprocess, sys, time, traceback
from collections import Counter, deque
from pathlib import Path

assert __debug__
D = Path(__file__).resolve().parent
O = Path(sys.argv[1]).resolve()
assert D.parent == O and O.name == 'dream_h162_attention_v1'
PY = sys.executable
OUT = O / 'results'
LOCKS = Path.home() / '.cache/dream_aime/gpu_locks'
DEVICES = (3, 6)
G = 1 << 30
PAD = 64 << 20
RESERVE = 20 * G
PKG = '5eac2af704b2ab67bf7e614d2c720a47beddd9d65aaccb56dcc702fb3fc80ce3'
MANIFEST = '3318c97027e8ffab53c3e6c05d8fea661797613c4f0a307b5acb56a13017423a'
assert (O/'package.sha256').read_text().strip() == PKG
assert hashlib.sha256((O/'manifest.json').read_bytes()).hexdigest() == MANIFEST
manifest = json.loads((O/'manifest.json').read_bytes())
for name in ['worker.py', 'verify.py', 'analysis.py']:
    assert hashlib.sha256((O/name).read_bytes()).hexdigest() == manifest[name]
sys.path.insert(0, str(O))
import worker as w

def log(*args):
    print(time.strftime('%FT%TZ', time.gmtime()), *args, flush=True)

def free():
    return shutil.disk_usage(O).free

def take(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False

def gpu(i):
    assert i in DEVICES
    s = subprocess.check_output(['nvidia-smi','-i',str(i),
        '--query-gpu=index,uuid,memory.free,compute_mode,name','--format=csv,noheader,nounits'],
        text=True, timeout=15).strip()
    idx, uid, mem, mode, name = map(str.strip, s.split(','))
    assert idx == str(i) and re.fullmatch(r'GPU-[0-9a-fA-F-]+',uid) and 'H200' in name, s
    return uid, int(mem), mode

def available(i, uuids):
    uid, mem, mode = gpu(i)
    return uid == uuids[i] and mem >= 40960 and mode == 'Default'

def cost(a):
    # Both jobs reserve full uncompressed size plus gzip and block/metadata headroom.
    return w.raw_size(a) + PAD

def preflight():
    if free() < RESERVE + PAD:sys.exit(75)
    for i in DEVICES:log('H200',i,gpu(i))
    subprocess.run([PY,'-I','-B','-u',str(O/'verify.py'),str(O)],check=True)
    spec = json.loads((O/'input/protocol.json').read_bytes())
    repo = 'models--' + spec['model'].replace('/','--')
    code = ('from transformers import AutoConfig; import sys; '
            'c=AutoConfig.from_pretrained(sys.argv[1],revision=sys.argv[2],'
            'trust_remote_code=True,local_files_only=True); '
            'assert c.num_hidden_layers==36 and c.hidden_size==4096')
    for f in sorted(O.glob('retry6_*/hub.txt'),key=lambda p:p.stat().st_mtime,reverse=True):
        hub = Path(f.read_text().strip())
        t = hub/repo/'snapshots'/spec['revision']
        if not hub.is_absolute() or not (t/'config.json').is_file():continue
        weights = []
        for n in ('model.safetensors','pytorch_model.bin'):
            idx = t/(n+'.index.json')
            if idx.is_file():
                weights = [t/x for x in set(json.loads(idx.read_bytes())['weight_map'].values())]
                break
            if (t/n).is_file():
                weights = [t/n]
                break
        if not weights or not all(p.is_file() and p.stat().st_size for p in weights):continue
        os.environ.update(HF_HUB_CACHE=str(hub),HUGGINGFACE_HUB_CACHE=str(hub),TRANSFORMERS_CACHE=str(hub))
        if subprocess.run([PY,'-B','-P','-c',code,spec['model'],spec['revision']]).returncode==0:
            log('Cache OK',hub)
            break
    else:sys.exit('No verified retry6 cache. No process stopped.')
    subprocess.run([PY,'-B','-P','-u',str(O/'worker.py'),str(O),'prepare'],check=True)

def old_processes():
    hits = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid != os.getuid():continue
            a = list(map(os.fsdecode,(p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')))
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if len(a)==5 and Path(a[0]).name=='bash' and a[2:]==[PY,str(O),str(LOCKS)]:
            q = Path(a[1])
            if q.name=='queue6.sh' and q.parent.parent==O and q.parent.name.startswith('retry6_'):
                hits.append(('queue',int(p.name)))
        if a==[PY,'-B','-P','-u',str(O/'worker.py'),str(O),'run']:
            hits.append(('worker',int(p.name)))
    return sorted(hits)

def handover(lock, uuids, data):
    if take(lock):return
    log('Single queue active. Waiting for GPU 3 and the next committed state.')
    while not take(lock):
        if (O/'FINISHED').exists() or (O/'COLLECTED').exists():
            log('Original queue is finalizing. Leaving it running.')
            sys.exit(0)
        hits = old_processes()
        assert hits and len(hits)==len(dict(hits)) and 'queue' in dict(hits), ('Unexpected queue owner',hits)
        ids = dict(hits)
        if 'worker' in ids and not available(3,uuids):
            log('GPU 3 not ready. GPU 6 continues.')
            time.sleep(30)
            continue
        role = 'worker' if 'worker' in ids else 'queue'
        pid = ids[role]
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:continue
        try:
            if hits != old_processes():continue
            assert os.path.samefile('/proc/%s/fd/9'%pid,O/'queue.lock')
            if role=='worker':
                assert int(Path('/proc/%s/stat'%pid).read_text().rsplit(')',1)[1].split()[1])==ids['queue']
                assert os.path.samefile('/proc/%s/fd/8'%pid,LOCKS/(uuids[6]+'.lock'))
                pending = [k for k in data if not (OUT/k).exists()]
                if len(pending)<2:
                    log('Last state already running; let single queue finish.')
                    sys.exit(0)
                mark = OUT/pending[0]/'done.json'
                log('Waiting for atomic publication',pending[0])
                check = 0
                while not mark.is_file():
                    if time.monotonic() >= check:
                        if hits != old_processes():break
                        check=time.monotonic()+3
                    time.sleep(.05)
                if not mark.is_file():continue
                if (O/'COLLECTED').exists() or (OUT/pending[-1]/'done.json').is_file():continue
            else:
                time.sleep(2)
            if hits != old_processes():continue
            if (O/'COLLECTED').exists() or (O/'FINISHED').exists():continue
            log('Handover: TERM only recognized single H162',role,pid)
            signal.pidfd_send_signal(fd,signal.SIGTERM)
        except (FileNotFoundError,ProcessLookupError):continue
        finally:os.close(fd)
        for _ in range(120):
            if take(lock):return
            time.sleep(1)
        sys.exit('Original lock not released. No parallel launch or forced kill.')

def child(data):
    rt = None
    for line in sys.stdin:
        k = line.strip()
        assert k in data and not (OUT/k).exists(),k
        log('START',k)
        if rt is None:
            rt = w.load(O,True)
            w.atomic(O/('environment_'+str(time.time_ns())+'_'+str(os.getpid())+'.json'),w.encode(rt.env))
        w.publish(rt,data[k],O)
        log('COMMIT',k)

def start_worker(i,uuids,lock):
    if not available(i,uuids):return None
    uid = uuids[i]
    with (LOCKS/(uid+'.lock')).open('ab') as gl:
        if not take(gl) or not available(i,uuids):return None
        logfile = O/('gpu%d_%s_%s.log'%(i,D.name,time.time_ns()))
        with logfile.open('xb') as f:
            p = subprocess.Popen([PY,'-B','-P','-u',str(D/'dual.py'),str(O),'worker'],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid),stdin=subprocess.PIPE,
                stdout=f,stderr=subprocess.STDOUT,pass_fds=(gl.fileno(),lock.fileno()))
        log('GPU',i,'PID',p.pid,'log',logfile)
        return p

def run(data,done,uuids,lock):
    remaining = deque(k for k in data if k not in done)
    running, assigned, cooldown = {}, {}, Counter()
    failures, retries = Counter(), Counter()
    tick = 0

    def summary():
        valid = sum(x['status']=='PASS' for x in done.values())
        counts = Counter(x['mode'] for x in done.values())
        s = (f"H162 {len(done)}/{len(data)} remaining={len(data)-len(done)} "
             f"PASS={valid} REVIEW={len(done)-valid} Q={counts['Q']} K={counts['K']} "
             f"disk={free()/G:.2f} GiB workers={sorted(running)}")
        w.atomic(O/'summary.txt',s+'\n')
        w.atomic(D/'status.json',w.encode(dict(done=len(done),assigned=assigned,
            processes={i:p.pid for i,p in running.items()},retries=retries,updated=time.time())))
        log(s)

    try:
        summary()
        while remaining or assigned:
            changed = False
            for i,p in list(running.items()):
                rc = p.poll()
                k = assigned.get(i)
                if k and (OUT/k).is_dir():
                    doc = json.loads((OUT/k/'state.json').read_bytes())
                    assert (OUT/k/'done.json').is_file() and doc['job']==k and doc['package']==PKG
                    assert k not in done
                    done[k] = doc
                    assigned.pop(i)
                    failures[i]=0
                    log('DONE',i,k,doc['status'])
                    changed=True
                if rc is None:continue
                p.stdin.close()
                del running[i]
                if rc != 86:
                    raise SystemExit(75 if rc==75 else 'Unexpected worker exit GPU %s code %s. See GPU log.'%(i,rc))
                failures[i]+=1
                cooldown[i] = time.monotonic()+300
                log('OOM',i,k,'cooldown 300s, consecutive',failures[i])
                if i in assigned:
                    k = assigned.pop(i)
                    retries[k]+=1
                    if retries[k]>6:sys.exit('OOM retry limit for '+k)
                    remaining.append(k)
                if failures[i]>6:
                    cooldown[i]=float('inf')
                    if all(failures[j]>6 for j in DEVICES):sys.exit('OOM retry limit both GPUs')
                changed=True
            if free() < RESERVE + PAD:
                log('Disk reserve reached; no further assignments')
                sys.exit(75)
            for i in DEVICES:
                if not remaining:break
                if i in assigned or time.monotonic()<cooldown[i]:continue
                k=remaining[0]
                required=RESERVE+PAD+cost(data[k])+sum(cost(data[j]) for j in assigned.values())
                if free()<required:
                    if assigned:break
                    log('Disk guard. Need GiB',required/G,'free',free()/G,'resume with the same command')
                    sys.exit(75)
                if i not in running:
                    if time.monotonic()<tick:continue
                    p=start_worker(i,uuids,lock)
                    if p is None:continue
                    running[i]=p
                assert k not in assigned.values() and k not in done and not (OUT/k).exists()
                assigned[i]=remaining.popleft()
                log('ASSIGN',i,k)
                running[i].stdin.write((k+'\n').encode())
                running[i].stdin.flush()
                changed=True
            if changed or time.monotonic()>=tick:summary()
            if time.monotonic()>=tick:tick=time.monotonic()+15
            if remaining or assigned:time.sleep(.4 if assigned else 4)
    finally:
        # EOF drains one in-flight job per process. Locks survive a supervisor crash.
        for p in running.values():
            try:p.stdin.close()
            except OSError:pass
        for p in running.values():p.wait()
    assert len(done)==len(data)
    running.clear()
    summary()

def manage(data):
    if (O/'FINISHED').exists():return
    preflight()
    uuids={i:gpu(i)[0] for i in DEVICES}
    assert len(set(uuids.values()))==2
    done={}
    def scan():
        for k,a in data.items():
            if k not in done and (OUT/k).exists():
                assert (OUT/k).resolve()==OUT/k
                done[k]=w.validate(OUT/k,a,PKG)
                if len(done)%100==0:log('Verified',len(done))
    scan()
    log('Previously verified',len(done))
    with (O/'queue.lock').open('ab') as lock:
        handover(lock,uuids,data)
        if (O/'FINISHED').exists():return
        assert not old_processes(), 'Old worker still present'
        scan()
        w.atomic(D/'reused.json',w.encode(sorted(done)))
        log('Exclusive lock, reusing',len(done),'remaining',len(data)-len(done))
        run(data,done,uuids,lock)
        w.atomic(O/'COLLECTED',str(len(data))+'\n')
        if free()<RESERVE+(512<<20):
            log('Data complete. Resume for final analysis with 20.5 GiB free.')
            sys.exit(75)
        log('Final checksums and analysis')
        subprocess.run([PY,'-B','-P','-u',str(O/'worker.py'),str(O),'finish'],
                       pass_fds=(lock.fileno(),),check=True)
        log('FINISHED',O/'h162_summary.zip')

if __name__=='__main__':
    data=w.jobs(O)
    assert all(re.fullmatch('[a-f0-9]{64}',k) and a['job']==k for k,a in data.items())
    if sys.argv[2]=='worker':
        try:child(data)
        except Exception as exc:
            traceback.print_exc()
            if re.search('CUDA out of memory|cudaErrorMemoryAllocation|OutOfMemoryError|CUDA error: out of memory',
                         type(exc).__name__+' '+str(exc),re.I):sys.exit(86)
            raise
    else:
        assert sys.argv[2]=='manage' and len(data)==2243
        manage(data)
H162DUAL
"$py" -I -B -c 'import sys;compile(open(sys.argv[1],"rb").read(),sys.argv[1],"exec")' "$d/dual.py"
log="$d/manager.log"
nohup "$py" -B -P -u "$d/dual.py" "$o" manage </dev/null >"$log" 2>&1 8>&8 &
pid=$!
echo "H162 manager PID=$pid | GPU 3 + 6 | 40 GiB per GPU | 20 GiB disk reserve"
echo "Monitor: tail -f $log"
echo "Summary: cat $o/summary.txt"
echo "Assignments: cat $d/status.json"
echo "GPU logs: tail -n 8 $o/gpu[36]_${d##*/}_*.log"
sleep 12
tail -n 20 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
)

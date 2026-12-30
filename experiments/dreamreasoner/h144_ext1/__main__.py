"""Install H144 into a private output directory and start one independent queue."""
import sys,os,subprocess,hashlib,io,tempfile,socket,getpass,shutil,zipfile,time
from pathlib import Path
assert __debug__
P=Path(sys.argv[0]).resolve()
def digest(data):return hashlib.sha256(data).hexdigest()
def install(root):
    def write(path,b):
        if path.exists():
            assert path.read_bytes()==b,('conflicting file',path)
            return
        t=path.with_name(path.name+'.install')
        t.write_bytes(b)
        t.replace(path)
    with zipfile.ZipFile(P) as z:
        payload=z.read('H144_Pilot64.zip')
        assert digest(payload)=='e3c9f37d7d75220222636fa3177ddb38a046015a5d64a5d180454d85cdcde173'
        write(root/'package.sha256',(digest(P.read_bytes())+'\n').encode())
        for n in ('__main__.py','worker.py','queue.sh','FORMAT.md'):
            b=z.read(n)
            if n.endswith('.py'):compile(b,n,'exec')
            write(root/n,b)
        d=root/'input'
        d.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(payload)) as inp:
            for n in inp.namelist():
                assert Path(n).name==n and n not in ('.','..')
                write(d/n,inp.read(n))
    subprocess.run([sys.executable,'-I','-B','-u',str(d/'verify.py')],check=True)
    if os.name=='posix':subprocess.run(['bash','-n',str(root/'queue.sh')],check=True)

def start():
    import fcntl
    assert socket.gethostname().split('.')[0]=='ext1' and getpass.getuser()=='evgeniystep'
    os.umask(0o077)
    cwd=Path.home()/'quantization/DLLMQuaRot'
    os.chdir(cwd)
    b=cwd/'out/aime2019_2026'
    root=b/'dream_h144_pilot59_h200_v1'
    assert b.is_dir() and b.resolve().is_relative_to('/data')
    root.mkdir(exist_ok=True)
    assert not root.is_symlink()
    lock=(root/'queue.lock').open('ab')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('H144 already running',root)
        return
    if shutil.disk_usage(root).free < (21<<30):sys.exit('Need 21 GiB free to start with 20 GiB reserve.')
    locks=Path.home()/'.cache/dream_aime/gpu_locks'
    locks.mkdir(parents=True,exist_ok=True)
    install(root)
    if (root/'FINISHED').exists():
        for name in ('h144_full','h144_summary'):
            f=root/(name+'.zip')
            with f.open('rb') as s:assert hashlib.file_digest(s,'sha256').hexdigest()==(root/(f.name+'.sha256')).read_text().split()[0]
        print('Archives verified',root,(root/'FINISHED').read_text())
        return
    env=os.environ.copy()
    for k in ('PYTHONOPTIMIZE','PYTHONHOME','PYTHONPATH'):env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
        PYTHONPATH=os.pathsep.join(map(str,[b/'dream_kvq4_trace_dreamreasoner_aime90_v1/src',
            b/'dream_star_kvq_paper_v2_9e7d697bfa96/python_deps',cwd,b/'dream_qumix_decodecal64x512_g128_b32_aime8_v2',
            b/'dream_qumix_b32_t09_g16384_holdout7_v1'])))
    log=root/f'queue_{time.time_ns()}.log'
    with log.open('xb') as f:
        proc=subprocess.Popen(['bash',str(root/'queue.sh'),sys.executable,str(root),str(locks)],env=env,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
    print('H144 PID',proc.pid,'H200 3-6, one GPU at a time, reserve 20 GiB')
    print('Monitor: tail -f',log)
    print('Progress: cat',root/'summary.txt')
    print('Archives:',root/'h144_summary.zip',root/'h144_full.zip')
    try:proc.wait(timeout=12)
    except subprocess.TimeoutExpired:pass
    print(log.read_text(errors='replace')[-2400:])
    if proc.poll() is not None:sys.exit(proc.returncode)

if sys.argv[1:]==['check']:
    with tempfile.TemporaryDirectory() as t:install(Path(t))
elif sys.argv[1:]==['start']:start()
else:sys.exit('Usage: python -I -B -u H144_Pilot_ext1.pyz check|start')

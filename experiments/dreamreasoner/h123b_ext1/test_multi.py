"""CPU-only scheduling test. Does not require ext1 or model weights."""
import threading
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import os
import multi
import test_cpu


def exercise(root):
    test_cpu.load(root)
    w=multi.original(root)
    w.guard=lambda:None
    w.proto='test'
    jobs=w.read(root/'plan.json')
    (root/'multi_locks').mkdir()
    multi.RUN=root
    seen=set()
    failed=[]
    mutex=threading.Lock()

    def publish(j,a):
        key=(j['fid'],a)
        if a!='A':
            with mutex:
                assert key not in seen
                if a=='C' and not failed:
                    failed.append(key)
                    raise MemoryError('simulated CUDA out of memory')
                seen.add(key)
            time.sleep(.001)
        original=j['tb' if a in 'AE' else 'ta']
        change=j['need_E'] if a in 'AE' else int(j['fid'][1:])%2
        natural=original+change
        forced=a in 'CE'
        if forced:
            assert change
        lock=dict(original=original,natural=natural,written=original if forced else natural,
                  path='abc' if a in 'AE' else 'def',pos=j['B' if a in 'AE' else 'A'],delay=1,forced=forced)
        d=w.temp()
        (d/'trace.jsonl.gz').write_bytes(b'test')
        w.save(d,j,a,1,dict(token_ids=[1],length=1,eos=True),lock,
               'generated' if a!='A' else 'native_H115',1)
    for j in jobs:
        publish(j,'A')
    done=w.resume(jobs)
    assert len(done)==294
    def lock(f):
        if os.name=='nt':
            import msvcrt
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                return True
            except OSError:
                return False
        return multi.locked(f)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(multi.work,w,jobs,publish,lock) for _ in range(4)]
        while any(not f.done() for f in futures):
            multi.scan(w,jobs,done)
            time.sleep(.1)
        assert sum(isinstance(f.exception(),MemoryError) for f in futures)==1
        for f in futures:
            if not isinstance(f.exception(),MemoryError):
                f.result()
    multi.work(w,jobs,publish,lock)
    assert multi.scan(w,jobs,done)==0 and len(done)==768
    assert len(seen)==378 and failed[0] in seen
    assert done==w.resume(jobs)
    multi.work(w,jobs,publish,lock)
    print('Four workers, 378 unique generated arms, one interrupted C, resume and aliases OK')


if __name__=='__main__':
    rows='\n'.join(f'{i}, GPU-{i}, {mem}, {mode}, NVIDIA H200' for i,mem,mode in
        [(0,90000,'Default'),(3,40960,'Default'),(4,40959,'Default'),(5,80000,'Exclusive_Process'),
         (6,90555,'Default'),(7,90000,'Default')])
    with patch('subprocess.check_output',return_value=rows):
        assert [x[1] for x in multi.gpu_list()]==[6,3]
    with tempfile.TemporaryDirectory() as d:
        exercise(Path(d))
    if os.name=='posix':
        multi.RUN=Path.cwd()
        multi.rehearse()

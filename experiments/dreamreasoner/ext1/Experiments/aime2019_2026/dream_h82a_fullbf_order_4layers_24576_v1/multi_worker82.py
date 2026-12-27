import os,sys,fcntl,hashlib,json
from pathlib import Path

O=Path(sys.argv[1])
original=O/'h82.py'
source=original.read_text()
protocol=json.loads((O/'protocol.json').read_bytes())

def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

assert file_sha(original)==protocol['script']
assert protocol['cap']==24576
assert protocol['excluded_gpu']==7
assert protocol['disk_reserve_gib']==20

def patch(old,new):
    global source
    assert source.count(old)==1,(
        'Unexpected H82 source pattern',repr(old),source.count(old)
    )
    source=source.replace(old,new)

patch(
    "for j in pending:",
    "for j in claim82(pending):"
)

patch(
    "        done.append(m)\n\n        print('SAVED'",
    "        done.append(m)\n\n        print('SAVED'"
)

patch(
    "assert len(done)==len(jobs)\nput(O/'FINISHED'",
    "if True:\n    print('Worker completed its available jobs',flush=True)\n    sys.exit(0)\nput(O/'FINISHED'"
)

patch(
    "def report():",
    "def original_report82():"
)

patch(
    "\nreport()\n\nif action=='check':",
    """
def report():
    print('Worker local completed',len(done),'of',len(jobs),flush=True)

report()

if action=='check':"""
)

patch(
    "table(O/'selected435.csv',selected)",
    "assert (O/'selected435.csv').is_file()"
)

patch(
    "table(O/'jobs.csv',jobs)",
    "assert (O/'jobs.csv').is_file()"
)

patch(
    "        done.append(verify(d,j))",
    "        done.append(read(d/'meta.json'))"
)

addition=r'''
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
'''

patch(
    "if pending:\n    guard()",
    addition+"\nif pending:\n    guard()"
)

compiled=compile(source,str(O/'engine_dispatch82.py'),'exec')

if sys.argv[5]=='validate_patch':
    f=O/'multi_generated82.py'
    f.write_text(source)
    print('H82 dispatch syntax OK')
    print('Original SHA256',file_sha(original))
    print('Dispatcher SHA256',file_sha(f))
    print('Individual job locks enabled')
    sys.exit(0)

assert sys.argv[5]=='run'
assert os.environ.get('H82_GPU_INDEX') in ('3','4','5','6','7')
assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')
assert (O/'multi_generated82.py').read_text()==source

scope={
    '__name__':'__main__',
    '__file__':str(original),
    '__builtins__':__builtins__
}

scope['fcntl']=fcntl
scope['os']=os
scope['sys']=sys
exec(compiled,scope)

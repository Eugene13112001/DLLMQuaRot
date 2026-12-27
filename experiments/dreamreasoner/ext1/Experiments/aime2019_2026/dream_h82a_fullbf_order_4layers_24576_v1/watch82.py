import sys,os,time,signal,subprocess,shutil
from pathlib import Path

root=Path(__file__).resolve().parent
reserve=20*2**30

def free():
    return shutil.disk_usage(root).free

if free()<reserve:
    print('STOP: disk below 20 GiB',flush=True)
    sys.exit(75)

child=subprocess.Popen(
    sys.argv[1:],
    start_new_session=True,
    pass_fds=(9,)
)

try:
    while child.poll() is None:
        if free()<reserve:
            print('STOP H82-A: disk below 20 GiB',flush=True)
            sys.exit(75)
        time.sleep(1)
    sys.exit(child.returncode)
finally:
    if child.poll() is None:
        try:
            os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()

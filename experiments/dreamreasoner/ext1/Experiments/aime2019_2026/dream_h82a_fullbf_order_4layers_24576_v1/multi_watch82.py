import os,sys,signal,subprocess,shutil,time
from pathlib import Path

O=Path(__file__).resolve().parent
LIMIT=20*2**30

if shutil.disk_usage(O).free<LIMIT:
    print('STOP: less than 20 GiB',flush=True)
    sys.exit(75)

p=subprocess.Popen(
    sys.argv[1:],
    stdin=subprocess.DEVNULL,
    start_new_session=True,
    pass_fds=(7,)
)

try:
    while p.poll() is None:
        if shutil.disk_usage(O).free<LIMIT:
            print('DISK STOP <20 GiB. Stopping H82 manager',flush=True)
            p.terminate()
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                print('Manager shutdown delayed. Check workers.',flush=True)
                p.terminate()
            sys.exit(75)
        time.sleep(1)

    sys.exit(p.returncode)

finally:
    if p.poll() is None:
        p.terminate()

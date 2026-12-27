import os,sys,time,signal,subprocess,shutil
from pathlib import Path
def run(args,free):
 if free()<20*2**30:
  print('STOP H64 <20 GiB',flush=True)
  return 75
 child=subprocess.Popen(args,start_new_session=True,pass_fds=(9,) if os.name=='posix' else ())
 try:
  while child.poll() is None:
   if free()<20*2**30:
    print('STOP H64 <20 GiB: leaving completed shards intact',flush=True)
    return 75
   time.sleep(1)
  return child.returncode
 finally:
  if child.poll() is None:
   if os.name=='posix':
    try:os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError:pass
   else:child.terminate()
   try:child.wait(timeout=10)
   except subprocess.TimeoutExpired:
    if os.name=='posix':os.killpg(child.pid,signal.SIGKILL)
    else:child.kill()
    child.wait()
if __name__=='__main__':
 root=Path(__file__).resolve().parent
 sys.exit(run(sys.argv[1:],lambda:shutil.disk_usage(root).free))

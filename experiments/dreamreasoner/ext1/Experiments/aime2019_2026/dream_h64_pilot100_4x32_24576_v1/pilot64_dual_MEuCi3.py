import os,sys,signal,subprocess as sp,time,hashlib,shutil,tempfile,json,fcntl
from pathlib import Path
py=sys.executable
O,A,R,L=map(Path,sys.argv[1:5])
src=O/'pilot64.py'
switch=Path(__file__).resolve()
script=src.read_bytes()
assert hashlib.sha256(script).hexdigest()=='b89f28a7e08abe6c38fe7e4be7bcb3e043d437f963b5fb4984942a37023b9a72','pilot64.py version mismatch'
assert (O/'collector.py').read_bytes()==script
def stamp(*a):print(time.strftime('%F %T %z'),*a,flush=True)
def reserve():
 if shutil.disk_usage(O).free<20*2**30:
  stamp('STOP /data below 20 GiB');raise SystemExit(75)
def lease(path):
 f=path.open('ab')
 try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:f.close();return None
 return f
def modify():
 s=script.decode()
 def replace(a,b):
  nonlocal s
  assert s.count(a)==1,a
  s=s.replace(a,b)
 replace('def report():','def original_report():')
 replace('import copy','''def report():
 if sys.argv[4]=='preflight':return
 with (O/'dual_report.lock').open('ab') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  done[:]=[json.loads((O/j['key']/'meta.json').read_bytes()) for j in jobs if (O/j['key']).is_dir()]
  original_report()
def claim_jobs():
 for job in pending:
  with (O/'dual_claims'/(job['key']+'.lock')).open('ab') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if not (O/job['key']).exists():yield job
import copy''')
 replace(' m=backup(j)',' m=True if (O/j["key"]).is_dir() else None')
 replace("if pending and sys.argv[4]=='check':","if sys.argv[4]=='preflight':")
 replace(' for j in pending:'," for j in claim_jobs():")
 replace("  done.append(m);report()","  report()")
 s=s[:s.index('assert len(done)==200')]+"print('slot finished',flush=True)\n"
 return compile(s,str(switch)+':collector','exec')
patched=modify()
if len(sys.argv)>5:
 sys.argv=[str(src),str(O),str(A),str(R),sys.argv[5]]
 exec(patched,dict(__name__='__main__',__file__=str(src),fcntl=fcntl))
 sys.exit(0)
reserve()
(O/'dual_claims').mkdir(exist_ok=True)
plan=json.loads((O/'plan.json').read_bytes())
keys=[x['uid']+'_'+m for x in plan if x['pilot'] for m in ['qumix_k4v4','dllm_kvq_k4v4']]
assert len(set(keys))==len(keys)==200
def remaining():return [k for k in keys if not (O/k).is_dir()]
args=[py,'-P','-u',str(switch),str(O),str(A),str(R),str(L)]
stamp('H64 dual preflight, 4 and 5 only, threshold 40 GiB, disk stop 20 GiB')
sp.run(args+['preflight'],check=True)
def cards():
 try:
  s=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,compute_mode','--format=csv,noheader,nounits'],text=True,timeout=15)
  result={}
  for line in s.splitlines():
   i,u,mem,mode=map(str.strip,line.split(','))
   if i in ('4','5') and mode=='Default' and u.startswith('GPU-') and mem.isdigit() and int(mem)>=40960:result[i]=u
  return result
 except (OSError,ValueError,sp.SubprocessError) as e:stamp(e);return {}
def acquire(i):
 u=cards().get(i)
 if not u:return
 fd=lease(L/(u+'.lock'))
 if fd is None:return
 time.sleep(2)
 if cards().get(i)==u:return u,fd
 fd.close()
def proc(p):
 try:return (p/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
 except OSError:return []
def previous():
 for d in Path('/proc').glob('[0-9]*'):
  try:
   if d.stat().st_uid!=os.getuid():continue
   v=proc(d)
   if len(v)!=7 or Path(v[0]).name!='bash' or v[1]!=str(O/'queue64_40.sh') or v[3:]!=list(map(str,[O,A,R,L])):continue
   for c in (d/'task'/d.name/'children').read_text().split():
    child=Path('/proc')/c
    if proc(child)==[v[2],'-P','-u',str(src),str(O),str(A),str(R),'run']:
     return child
  except OSError:continue
held={}
def handover():
 start=time.monotonic()
 while True:
  reserve()
  if (O/'FINISHED').exists():sys.exit(0)
  lock=lease(O/'queue.lock')
  if lock:return lock
  worker=previous()
  if not worker or len(remaining())<2:
   if time.monotonic()-start>180:sys.exit('Old queue busy or final task. Left unchanged.')
   time.sleep(3);continue
  start=time.monotonic()
  if '4' not in cards():
   stamp('Waiting for GPU 4, old queue continues');time.sleep(30);continue
  try:
   pid=int(worker.name)
   fd=os.pidfd_open(pid)
  except OSError:continue
  try:
   if previous()!=worker:continue
   key=None
   for path in (worker/'fd').glob('*'):
    try:f=Path(os.readlink(path))
    except OSError:continue
    if f.name=='hidden.bf16' and f.parent.parent==O:
     key=next((k for k in keys if f.parent.name.startswith('.partial_'+k+'_')),None)
   if not key:
    time.sleep(1);continue
   stamp('Keeping old generation until saved',key,'PID',pid)
   while not (O/key/'meta.json').is_file():
    reserve()
    if not worker.exists():break
    time.sleep(.15)
   if not worker.exists():continue
   if not (O/key/'meta.json').is_file() or previous()!=worker:continue
   if len(remaining())<2:sys.exit('Last generation left to original queue')
   slot=acquire('4')
   if not slot:
    stamp('GPU 4 no longer available, keeping original worker');time.sleep(5);continue
   if previous()!=worker or len(remaining())<2:
    slot[1].close();continue
   try:signal.pidfd_send_signal(fd,signal.SIGTERM)
   except BaseException:
    slot[1].close();raise
   held['4']=slot
   stamp('Saved',key,'switching queue; any next incomplete shard stays separate')
   for _ in range(120):
    reserve()
    lock=lease(O/'queue.lock')
    if lock:return lock
    time.sleep(1)
   sys.exit('Old lock still held. No second queue started.')
  except ProcessLookupError:continue
  finally:os.close(fd)
lock=handover()
stamp('Dual queue owns queue.lock | remaining',len(remaining()))
live={};cool={'4':0,'5':0}
stop=False
try:
 while True:
  reserve()
  for i,(child,fd,log) in list(live.items()):
   rc=child.poll()
   if rc is None:continue
   fd.close();del live[i]
   tail=log.read_text(errors='replace')[-2500:]
   stamp('GPU',i,'exit',rc,tail)
   if rc==75:sys.exit(75)
   if rc:
    if any(x in tail.lower() for x in ('out of memory','outofmemoryerror','devices are busy')):
     cool[i]=time.time()+900;stamp('GPU',i,'cooldown 15 min')
    else:stop=True
  if not live and not remaining():break
  if stop and not live:sys.exit('Worker error, see attempt logs. Completed jobs kept.')
  for i in ('4','5'):
   if stop or i in live or time.time()<cool[i] or len(remaining())<=len(live):continue
   slot=held.pop(i,None) or acquire(i)
   if not slot:continue
   u,fd=slot
   if cards().get(i)!=u:
    fd.close();continue
   reserve()
   with tempfile.NamedTemporaryFile(prefix='attempt_dual'+i+'_',suffix='.log',dir=O,delete=False) as out:
    child=sp.Popen(args+['run'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=u),stdout=out,stderr=sp.STDOUT,pass_fds=(lock.fileno(),fd.fileno(),9))
   live[i]=(child,fd,Path(out.name))
   stamp('GPU',i,'PID',child.pid,'log',out.name)
  stamp('Active',sorted(live),'remaining',len(remaining()))
  time.sleep(15)
finally:
 for child,fd,log in live.values():
  if child.poll() is None:child.terminate()
 for child,fd,log in live.values():child.wait()
reserve()
stamp('Full checksum verification')
sp.run([py,'-P','-u',str(src),str(O),str(A),str(R),'check'],check=True)
assert (O/'FINISHED').is_file()
stamp('COMPLETE',O)

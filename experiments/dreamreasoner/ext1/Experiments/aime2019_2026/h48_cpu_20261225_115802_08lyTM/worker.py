import os,sys,resource,ctypes as ct,errno,json,signal,socket
import math,collections,collections.abc,itertools,functools,heapq,bisect,operator,typing,re,string,random,statistics,decimal,fractions,copy,queue,array,datetime,time,cmath,hashlib,struct,io,contextlib,types,dataclasses,enum,inspect,ast,traceback,dis,unicodedata,weakref,typing as tp
from typing import *
code=open(sys.argv[1],'rb').read()
fn=sys.argv[2]
assert sys.platform=='linux' and os.geteuid()!=0 and sys.flags.isolated and sys.flags.no_site
for name,n in [('CPU',6),('AS',1024**3),('CORE',0),('FSIZE',4194304)]:
    r=getattr(resource,'RLIMIT_'+name)
    hi=resource.getrlimit(r)[1]
    if hi!=-1:assert hi>=n
    resource.setrlimit(r,(n,n))
signal.signal(signal.SIGXFSZ,signal.SIG_DFL)
assert len(os.listdir('/proc/self/task'))==1
lib=ct.CDLL('libseccomp.so.2')
def func(name,ret,*args):
    f=getattr(lib,'seccomp_'+name);f.restype=ret;f.argtypes=args;return f
I=ct.c_int;P=ct.c_void_p;U=ct.c_uint32
ctx=func('init',P,U)(0x50000|errno.EPERM)
assert ctx
resolve=func('syscall_resolve_name',I,ct.c_char_p)
rule=func('rule_add',I,P,U,I,U)
for name in 'read write close fstat lseek brk mmap munmap mprotect mremap madvise futex clock_gettime gettimeofday getrusage getpid gettid getrandom rt_sigreturn sigaltstack rt_sigaction rt_sigprocmask exit exit_group'.split():
    nr=resolve(name.encode())
    if nr>=0:assert rule(ctx,0x7fff0000,nr,0)==0
load=func('load',I,P)
assert ct.CDLL(None).prctl(38,1,0,0,0)==0
os.closerange(3,1048576)
assert load(ctx)==0
for test in (lambda:os.open('/etc/passwd',os.O_RDONLY),lambda:socket.socket(),lambda:os.listdir('/')):
    try:test()
    except OSError as e:assert e.errno==errno.EPERM
    else:os._exit(90)
os.write(2,b'H48_FILTER_OK\n')
env={'__name__':'__main__','__builtins__':__builtins__}
if fn:env.update({k:v for k,v in vars(typing).items() if not k.startswith('_')})
sys.setrecursionlimit(100000)
try:
    obj=compile(code.decode('utf8'),'<candidate>','exec',dont_inherit=True)
except (SyntaxError,ValueError,OverflowError) as e:
    print('SYNTAX',str(e)[:300],file=sys.stderr);sys.exit(24)
try:
    if fn:
        args=[json.loads(line) for line in sys.stdin if line.strip()]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(obj,env)
            val=getattr(env['Solution'](),fn)(*args)
        print(json.dumps(val,allow_nan=False,separators=(',',':')))
    else:exec(obj,env)
except (ImportError,PermissionError) as e:
    print('ENV',repr(e)[:300],file=sys.stderr);sys.exit(25)
except MemoryError:sys.exit(26)
except Exception as e:
    print('RUNTIME',type(e).__name__,str(e)[:500],file=sys.stderr);sys.exit(27)

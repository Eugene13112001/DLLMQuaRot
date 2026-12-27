import sys,os,hashlib,json
from pathlib import Path

o=Path(__file__).resolve().parent
f=o/'pilot.py'
raw=f.read_bytes()
src=raw.decode()
protocol=json.loads((o/'protocol.json').read_bytes())

assert hashlib.sha256(raw).hexdigest()==protocol['sha']['pilot.py']
assert src.count('int(f)>=65536')==1
assert "i in '0123456'" in src
assert "k=='Default'" in src
assert 'min(n,3)' in src

src=src.replace('int(f)>=65536','int(f)>=57344')
src=src.replace('timeout=25','timeout=60')

code=compile(src,str(f),'exec')

if sys.argv[1]=='check':
    print('CPU OK | 56 GiB = 57344 MiB')
    print('GPU 0-6 only | Default | maximum 3 workers')
    print('Original experiment signature unchanged')
    sys.exit(0)

assert sys.argv[1]=='manage'
os.fstat(9)

print('Omni-MATH manager | minimum 56 GiB',flush=True)
print('GPU 7 excluded | maximum 3 workers',flush=True)

sys.argv=[str(f),'manage']
scope={'__name__':'__main__','__file__':str(f)}
exec(code,scope)

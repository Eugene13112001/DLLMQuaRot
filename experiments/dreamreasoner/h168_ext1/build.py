"""Package the frozen inputs with the original H162 cache reconstruction and queue."""
from pathlib import Path
import zipfile,subprocess,sys,hashlib,json
D=Path(__file__).resolve().parent
S=D.parent/'h162_ext1'
O=D.parents[2]/'out/h168_offline'
dl=Path.home()/'Downloads'
sha=lambda b:hashlib.sha256(b).hexdigest()
files={}
for name in ['worker.py','__main__.py','queue.sh','run.py','verify.py','probe168.py','branch.py']:
    text=((S if name in ['worker.py','__main__.py','queue.sh'] else D)/name).read_text('utf-8-sig')
    if name in ['__main__.py','queue.sh']:
        text=text.replace('dream_h162_attention_v1','dream_h168_mechanism_v2').replace('H162','H168').replace('h162_summary','h168_summary').replace('worker.py','run.py')
    if name.endswith('.py'):compile(text,name,'exec')
    files[name]=text.encode()
for n in ['pairs.csv','jobs.json.gz']:files['input/'+n]=(O/n).read_bytes()
src=dl/'h162_summary.zip'
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='41c75322c5a2a23590edcb7816a14d0ece81dd4503c4c33066fd36bd0192e90b'
with zipfile.ZipFile(src) as z:files['input/protocol.json']=z.read('input/protocol.json')
files['manifest.json']=json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True).encode()
out=dl/'H168_v2_ext1.pyz'
with zipfile.ZipFile(out,'w') as f:
    for name,b in files.items():f.writestr(zipfile.ZipInfo(name),b,zipfile.ZIP_DEFLATED)
subprocess.run([sys.executable,'-I','-B',str(out),'check'],check=True)
h=sha(out.read_bytes())
out.with_suffix('.pyz.sha256').write_bytes((h+'  '+out.name+'\n').encode())
print(out,h,out.stat().st_size)

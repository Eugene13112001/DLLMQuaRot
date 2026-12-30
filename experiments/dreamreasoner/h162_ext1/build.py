from pathlib import Path
import hashlib,json,zipfile,sys,subprocess
D=Path(__file__).resolve().parent
R=D.parents[2]/'out'
dl=Path.home()/'Downloads'
out=dl/'H162_ext1.pyz'
sha=lambda b:hashlib.sha256(b).hexdigest()
files={}
for name in ['__main__.py','worker.py','queue.sh','analysis.py','verify.py','README.md','read_matrix.py']:
    b=(D/name).read_text(encoding='utf-8-sig').rstrip().replace('\r\n','\n')+'\n'
    if name.endswith('.py'):compile(b,name,'exec')
    files[name]=b.encode()
for name in ['jobs.jsonl.gz','records.jsonl.gz','traces.jsonl.gz','sources.json']:
    files['input/'+name]=(R/'h162_ext1'/name).read_bytes()
for h,name in [(144,'protocol.json'),(137,'blocks.jsonl.gz'),(161,'all.csv.gz'),(155,'cases.csv'),(156,'inputs.jsonl.gz'),(156,'states.csv')]:
    p=R/f'h{h}_offline'
    b=(p/name).read_bytes()
    assert sha(b)=={l[66:]:l[:64] for l in (p/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[name]
    files['input/'+name]=b
files['manifest.json']=json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True).encode()
with zipfile.ZipFile(out,'w') as z:
    for name,b in files.items():z.writestr(zipfile.ZipInfo(name),b)
subprocess.run([sys.executable,'-I','-B',str(out),'check'],check=True)
h=sha(out.read_bytes())
print(out,h,out.stat().st_size)
out.with_suffix('.pyz.sha256').write_bytes((h+'  '+out.name+'\n').encode())
for src,dst in [('start.sh','H162_start_ext1.txt'),('upload.py','H162_upload_start.py')]:
    b=(D/src).read_text(encoding='utf-8-sig').replace('PACKAGE_HASH',h).replace('\r\n','\n')
    (dl/dst).write_bytes(b.encode())

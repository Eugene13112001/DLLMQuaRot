"""Assemble the independent CPU-checked H180-A/B package for ext1."""
from pathlib import Path
import zipfile,json,hashlib,subprocess,sys
D=Path(__file__).resolve().parent
S=D.parent/'h162_ext1'
O=D.parents[2]/'out/h180_offline'
dl=Path.home()/'Downloads'
sha=lambda b:hashlib.sha256(b).hexdigest()
files={}
def patch(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)
for f in ['run.py','measure.py','queue.sh']:
    files[f]=(D/f).read_text('utf-8-sig').encode()
s=(S/'worker.py').read_text('utf-8-sig')
# QuMix overwrites keys/values in place. Its Observer has saved the raw RoPE keys and values.
s=patch(s,'        raw=cache\n','        raw=obs.exact_cache(cache) if obs is not None else cache\n')
s=s.split('def raw_size(')[0]
files['worker.py']=s.encode()
s=(S/'__main__.py').read_text('utf-8-sig')
s=s.replace('dream_h162_attention_v1','dream_h180_ab_gpu7_v1').replace('h162_summary','h180_ab').replace('H162','H180_AB')
s=patch(s,"str(root/'verify.py'),str(root)","str(root/'run.py'),str(root),'check'")
s=patch(s,'H200 3-6, one GPU at a time','H200 GPU 7 only, 40 GiB minimum, load <=20%')
files['__main__.py']=s.encode()
src=dl/'h162_summary.zip'
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='41c75322c5a2a23590edcb7816a14d0ece81dd4503c4c33066fd36bd0192e90b'
with zipfile.ZipFile(src) as z:protocol=json.loads(z.read('input/protocol.json'))
for n in ['protocol.json','AB_grid.csv','AB_contexts.csv','AB_queue.csv.gz']:
    b=(O/n).read_bytes()
    assert sha(b)+'  '+n in (O/'SHA256.txt').read_text().splitlines()
    if n=='protocol.json':
        for k,v in json.loads(b).items():
            if k in ('model','revision','torch','transformers','calibration_sha','mask_id'):assert protocol[k]==v
            protocol[k]=v
        b=json.dumps(protocol,sort_keys=True).encode()
    files['input/'+n]=b
files['input/jobs.jsonl.gz']=(O/'AB_inputs.jsonl.gz').read_bytes()
assert sha(files['input/jobs.jsonl.gz'])=='7ff7cbc9f5141f3293e606179477fef5a346dd9cc2e1365b050eeae36328486b'
files['manifest.json']=json.dumps({k:sha(v) for k,v in files.items()},sort_keys=True).encode()
out=dl/'H180_AB_ext1.pyz'
with zipfile.ZipFile(out,'w') as z:
    for name,b in files.items():z.writestr(zipfile.ZipInfo(name),b,zipfile.ZIP_DEFLATED)
subprocess.run([sys.executable,'-I','-B','-u',str(out),'check'],check=True)
h=sha(out.read_bytes())
out.with_suffix('.pyz.sha256').write_bytes((h+'  '+out.name+'\n').encode())
print(out,h,out.stat().st_size)

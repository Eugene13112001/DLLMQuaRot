from pathlib import Path
import hashlib,sys,zipfile,subprocess,shutil
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
def sha(f):
    with f.open('rb') as ip:return hashlib.file_digest(ip,'sha256').hexdigest()
css="""body{font:17px/1.53 Segoe UI,Arial,sans-serif;background:#eff4f5;color:#142f40;margin:0}article{max-width:1070px;background:white;padding:3vw 5vw;margin:auto;border-top:8px solid #08786d}h1,h2{line-height:1.13;letter-spacing:-.02em}h1{font-size:clamp(28px,4vw,43px)}h1+p{background:#e2f5ef;padding:1.1em;border-left:4px solid #06746c}h2{font-size:26px;margin-top:1.6em}table{width:100%;border-collapse:collapse;font-size:16px;font-variant-numeric:tabular-nums}th{color:white;background:#14364f;text-align:left}th,td{padding:10px 8px;border-bottom:1px solid #e1eaef}tr:nth-child(even){background:#f5f8fa}div{overflow:auto}strong{color:#056057}code{overflow-wrap:anywhere}li{margin:5px 0}@media print{body{font-size:11pt}article{padding:0}table{font-size:9pt}div{overflow:visible}h2{break-after:avoid}tr{break-inside:avoid}th{color:black;background:#eee}}"""
doc=MarkdownIt('commonmark',{'html':False}).enable('table').render((D/'README.md').read_text(encoding='utf-8-sig'))
assert doc.count('<table>')>=3
(D/'H144.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H144 · Аудит воспроизведения</title><style>'+css+'</style><article>'+doc.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</article></html>',encoding='utf-8')
def bundle(name,files,full):
    out=P/(name+'.zip')
    checks={k:sha(D/k) for k in sorted(files)}
    text=''.join(v+'  '+k+'\n' for k,v in checks.items())
    if full:(D/'SHA256.txt').write_bytes(text.encode())
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for k in checks:z.write(D/k,k,compress_type=zipfile.ZIP_STORED if k.endswith(('.npz','.gz')) else zipfile.ZIP_DEFLATED)
        z.writestr('SHA256.txt',text.encode())
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist())==len(checks)+1 and z.read('SHA256.txt')==text.encode()
        for k,h in checks.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    digest=sha(out)
    out.with_suffix('.zip.sha256').write_bytes((digest+'  '+out.name+'\n').encode())
    print('ZIP verified',out,len(checks)+1,out.stat().st_size,digest)
bundle('H144_Pilot64',['replay64.jsonl.gz','anchors_bf16.npz','pilot64.csv','anchors.csv','matched_inputs.csv','protocol.json','verify.py','README.md','H144.html'],False)
bundle('H144_Offline',[p.name for p in D.iterdir() if p.is_file() and p.name!='SHA256.txt'],True)
shutil.copyfile(D/'H144.html',P/'H144_Offline.html')
subprocess.run([sys.executable,'-B',str(D/'verify.py')],check=True)

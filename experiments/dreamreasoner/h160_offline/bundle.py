from pathlib import Path
import hashlib,zipfile,os,sys,subprocess,tempfile
from markdown_it import MarkdownIt
D=Path(__file__).parent.resolve()
os.chdir(D)
dl=Path.home()/'Downloads'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
css="""body{font:17px/1.53 system-ui;background:#edf3f6;color:#172e43;margin:auto}article{max-width:1070px;margin:auto;padding:3vw 5vw;background:white;border-top:9px solid #09776c}h1{font-size:clamp(28px,4vw,43px);line-height:1.13}h1+p{background:#e2f5ef;border-left:5px solid #08786d;padding:18px}h2{line-height:1.27;margin-top:1.7em}div{overflow:auto}table{width:100%;font-size:15px;font-variant-numeric:tabular-nums;border-collapse:collapse}th{background:#14364f;color:white}td,th{padding:9px;text-align:left;border-bottom:1px solid #d5e0e9}tr:nth-child(even){background:#f1f7fa}strong{color:#056057}li{margin:9px 0;overflow-wrap:anywhere}@media print{body{font-size:11pt}article{padding:0}table{font-size:9pt}div{overflow:visible}th{color:black}tr{break-inside:avoid}h2,h3{break-after:avoid}}"""
md=Path('README.md').read_text(encoding='utf-8-sig')
body=MarkdownIt('commonmark',{'html':False}).enable('table').render(md)
assert body.count('<table>')>=3
from viewer import show,style
css+=style
body+=show()
assert body.count('<details ')==body.count('</details>') and body.count('</details>')==227
html=('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H160 · Возврат к предыдущему контексту</title><style>'+css+'</style><article>'+body.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</article></html>').encode()
Path('H160.html').write_bytes(html)
(dl/'H160_Offline.html').write_bytes(html)
files=sorted(p for p in D.iterdir() if p.is_file() and p.name!='SHA256.txt' and p.suffix!='.log')
Path('SHA256.txt').write_bytes(''.join(f'{sha(p)}  {p.name}\n' for p in files).encode())
out=dl/'H160_Offline.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[D/'SHA256.txt']:z.write(p,p.name)
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    z.extractall(t)
 subprocess.run([sys.executable,'-B','verify.py','--archive'],cwd=t,check=True)
out.with_suffix('.zip.sha256').write_bytes((sha(out)+'  '+out.name+'\n').encode())
print('ZIP OK',len(files)+1,sha(out),out.stat().st_size)

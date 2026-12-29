from pathlib import Path
import hashlib,zipfile,os,shutil,mistune
os.chdir(Path(__file__).parent)
def sha(x):return hashlib.sha256(x).hexdigest()
dest=Path.home()/'Downloads'
html=mistune.create_markdown(plugins=['table'])(Path('H123.md').read_text(encoding='utf-8-sig'))
assert html.count('<table>')==6
head="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H123 · Преждевременная фиксация токена</title>
<style>body{background:#f6f7f8;color:#182e42;margin:0;font:17px/1.58 system-ui,Arial,sans-serif}main{max-width:970px;margin:2em auto;background:white;padding:5%;border-top:6px solid #08786d}h1{font-size:clamp(28px,4vw,39px);line-height:1.15;letter-spacing:-.03em}h1+p{color:#10695f;font-weight:600}h1+p+p{padding:1.1em;background:#e6f4f2;border-left:4px solid #08786d}h2{font-size:1.48em;margin-top:1.7em;line-height:1.25}h3{font-size:1.1em}table{width:100%;border-collapse:collapse;font-size:.95em;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #d6e0e6;padding:10px}th{background:#193952;color:white}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f1f5f7}tbody tr:hover{background:#e2f5ee}li{margin-bottom:1em}.scroll{overflow:auto}article{padding:1em 1.4em;background:#f6f8fa}aside{display:grid;grid-template-columns:110px 1fr 68px;align-items:center;margin-top:8px;gap:8px;font-size:15px}i{height:15px;background:#14776d}b{font-variant-numeric:tabular-nums}aside:nth-of-type(even) i{background:#5075a2} @media print{body{background:white;font-size:10pt}main{padding:0;margin:0}table,article,tr{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}}</style><main>"""
html=html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
Path('H123.html').write_text(head+html+'</main></html>',encoding='utf8')
shutil.copyfile('H123.html',dest/'H123_Offline.html')
files=sorted([f for f in Path('.').rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name!='SHA256.txt' and f.suffix not in ['.log','.zip']])
m={f.as_posix():sha(f.read_bytes()) for f in files}
Path('SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in m.items()),encoding='ascii')
a=dest/'H123_Offline.zip'
with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for k in [*m,'SHA256.txt']:z.write(k)
with zipfile.ZipFile(a) as z:
    assert z.testzip() is None and all(sha(z.read(k))==v for k,v in m.items())
    print(len(z.namelist()),'files OK',a,a.stat().st_size)
h=sha(a.read_bytes())
Path(str(a)+'.sha256').write_text(h+'  '+a.name+'\n',encoding='ascii')
print(h)

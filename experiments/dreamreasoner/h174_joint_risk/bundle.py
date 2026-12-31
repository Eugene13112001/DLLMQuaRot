"""Private local report and checksummed archive. No raw text or prompts are sent to Git."""
import hashlib,zipfile,shutil,json
from pathlib import Path
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
O=Path('out/h174_joint_risk')
downloads=Path.home()/'Downloads'
src=(D/'README.md').read_text('utf8')
import re,base64,io,html
from matplotlib.mathtext import math_to_image
eq=[]
def display(match):
    line = chr(36)+' '.join(match.group(1).split()).replace(r'\bigg','')+chr(36)
    buf = io.BytesIO()
    math_to_image(line,buf,format='svg',color='#153952')
    enc = base64.b64encode(buf.getvalue()).decode()
    eq.append('<div class="formula"><img alt="'+html.escape(line,quote=True)+'" src="data:image/svg+xml;base64,'+enc+'"></div>')
    return f'EQUATION{len(eq)}END'
src = re.sub(r'\$\$(.*?)\$\$',display,src,flags=re.S)
src = src.replace('../h173_offline/README.md','https://github.com/Eugene13112001/DLLMQuaRot/blob/124118c/experiments/dreamreasoner/h173_offline/README.md')
style=""".formula{overflow:auto;background:white;border-left:3px solid #309385;padding:18px}.formula img{zoom:1.45;max-width:100%}@media(max-width:700px){.formula img{max-width:none;zoom:1.15}}body{font:18px/1.53 system-ui,sans-serif;color:#142e40;background:#f6f7fa;margin:auto;max-width:1050px;padding:3vw}h1{font-size:2.1em;line-height:1.13}h2{border-top:2px solid #b6d2d6;padding-top:1em;margin-top:1.7em}a{color:#096875}table{font:16px/1.4 system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white;display:block;overflow:auto;width:fit-content}td,th{padding:10px;border-bottom:1px solid #d5dadf}th{background:#153952;color:white}body>p:first-of-type{background:#ddf0eb;padding:1em;border-left:5px solid #176a5f}li{margin:0.6em 0}@media print{body{font-size:11pt}table{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}}"""
report='<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H174 · Совместный риск смены токена и позиции</title><style>'+style+'</style><body>'+MarkdownIt().enable('table').render(src)+'</body></html>'
for idx,f in enumerate(eq,1):
    report=report.replace(f'<p>EQUATION{idx}END</p>',f)
print('Formula count',len(eq),'tables',report.count('<table>'))
assert 'EQUATION' not in report and len(eq)>=10 and report.count('<table>')==6
(O/'H174.html').write_text(report,encoding='utf8')
shutil.copy2(O/'H174.html',downloads/'H174.html')
files={p.name:p for p in O.iterdir() if p.is_file() and p.name!='SHA256.txt'}
files.update({'code/'+p.name:p for p in D.glob('*') if p.is_file()})
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest={k:sha(p.read_bytes()) for k,p in sorted(files.items())}
(O/'SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in manifest.items()),encoding='utf8')
z=downloads/'H174_Offline.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
    for k,p in sorted(files.items()):f.write(p,k)
    f.write(O/'SHA256.txt','SHA256.txt')
with zipfile.ZipFile(z) as f:
    assert f.testzip() is None and all(sha(f.read(k))==v for k,v in manifest.items())
    print('OK',len(f.namelist()),z.stat().st_size,sha(z.read_bytes()))

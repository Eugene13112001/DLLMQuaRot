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
assert body.count('<table>')==2 and body.count('<h2>')==5
html=('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H151 · Где теряется правильный ответ BF16</title><style>'+css+'</style><article>'+body.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</article></html>').encode()
import csv,html as esc
def safe(v):return esc.escape(str(v))
cards=['<h2>Приложение · 44 размеченных случая</h2><p>Откройте строку для разбора ошибки. В числителе — расхождения значений, в знаменателе — число проверок. Прочерк означает отсутствие проверки.</p>']
with open('timing.csv',encoding='utf8') as file:
 data=list(csv.DictReader(file))
for group,label in [('reason','Рассуждение'),('output','Финальное объяснение и код')]:
 cards.append('<h3>'+label+'</h3>')
 for r in sorted(data,key=lambda x:x['uid']):
    if r['stage']!=group:continue
    def ratio(area):
        return r[area+'_v']+'/'+r[area+'_n'] if int(r[area+'_n']) else '—'
    q='QuMix' if r['q']=='Q' else 'dLLM-KVQ'
    cards.append(f"""<details style="padding:12px;border-bottom:1px solid #d5e0e9"><summary style="cursor:pointer">{safe(r['uid'])} · {q} · блок {int(r['block_id'])}</summary>
<p><strong>{safe(r['reason'])}</strong></p><pre style="white-space:pre-wrap">{safe(r['excerpt'])}</pre>
<p>Позиция {r['anchor']} · вся история {ratio('prior')} · последние 8 блоков {ratio('last8')} · текущий блок {ratio('here')}</p></details>""")
html=html.replace(b'</article>',(''.join(cards)+'</article>').encode())
assert html.count(b'<details')==44
Path('H151.html').write_bytes(html)
(dl/'H151_Offline.html').write_bytes(html)
import shutil
Path('inputs').mkdir(exist_ok=True)
shutil.copyfile('../h150_offline/checks.csv.gz','inputs/checks.csv.gz')
files=sorted(p for p in D.rglob('*') if p.is_file() and p.name!='SHA256.txt' and '__pycache__' not in p.parts)
Path('SHA256.txt').write_bytes(''.join(f'{sha(p)}  {p.relative_to(D).as_posix()}\n' for p in files).encode())
out=dl/'H151_Offline.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[D/'SHA256.txt']:z.write(p,p.relative_to(D).as_posix())
with tempfile.TemporaryDirectory() as t:
 with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    z.extractall(t)
 subprocess.run([sys.executable,'-B','verify.py','--archive'],cwd=t,check=True)
out.with_suffix('.zip.sha256').write_bytes((sha(out)+'  '+out.name+'\n').encode())
print('ZIP OK',len(files)+1,sha(out),out.stat().st_size)

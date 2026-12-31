"""Private local report and checksummed archive. No raw text or prompts are sent to Git."""
import hashlib,zipfile,shutil,json
from pathlib import Path
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
O=Path('out/h176_after')
downloads=Path.home()/'Downloads'
src=(D/'README.md').read_text('utf8')
style="""body{font:18px/1.53 system-ui,sans-serif;color:#142e40;background:#f6f7fa;margin:auto;max-width:1050px;padding:3vw}h1{font-size:2.1em;line-height:1.13}h2{border-top:2px solid #b6d2d6;padding-top:1em;margin-top:1.7em}a{color:#096875}table{font:16px/1.4 system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white;display:block;overflow:auto;width:fit-content}td,th{padding:10px;border-bottom:1px solid #d5dadf}th{background:#153952;color:white}body>p:first-of-type{background:#ddf0eb;padding:1em;border-left:5px solid #176a5f}li{margin:0.6em 0}@media print{body{font-size:11pt}table{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}}"""
report='<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H176_After · Что происходит после перестановки</title><style>'+style+'</style><body>'+MarkdownIt().enable('table').render(src)+'</body></html>'
assert report.count('<table>')>=5
import csv
with (O/'means.csv').open(encoding='utf8') as file:
    series=[r for r in csv.DictReader(file) if r['scope'] in ['main','Q','K','clean','Pure','fixed32'] and r['outcome'] in ['gain','loss']
        and r['window'] in ['b1','b2','b4','b8','b16','b32','b64','b128']]
series=[{k:v for k,v in r.items() if k in ['outcome','window','scope','pairs','dP','dT','dactual','dTpct','dPpct','dactualpct']} for r in series]
chart="""<section style="background:white;padding:16px;border-radius:12px"><strong>Разность B − A по числу блоков</strong>
<div><select id="group"><option value="main">Оба квантователя</option><option value="Q">QuMix</option><option value="K">dLLM-KVQ</option><option value="Pure">Pure</option><option value="clean">Без цикла и лимита</option><option value="fixed32">Общие первые 32 блока</option></select>
<select id="val"><option value="dactual">Фактический порядок</option><option value="dP">Предложенный порядок</option><option value="dT">Значение</option></select>
<select id="unit"><option value="">Число событий</option><option value="pct">Частота, п.п.</option></select></div>
<style>select{font:inherit;font-size:15px;margin-top:8px;padding:5px;border:1px solid #90abbb;border-radius:6px;color:#142e40}</style>
<div id="plot"></div><span style="color:#007067">● Исправления</span>　<span style="color:#ae3f22">● Регрессии</span>　Среднее по задачам. На длинных горизонтах выборка меняется.</section>
<script>
const data=SERIES;
const el=id=>document.getElementById(id);
function draw(){
 const key=el('val').value+el('unit').value;
 const a=data.filter(r=>r.scope===el('group').value && r[key]).map(r=>[+r.window.slice(1),+r[key],r.outcome]);
 const scale=Math.max(.01,...a.map(r=>Math.abs(r[1])));
 let line='<svg viewBox="0 0 920 315" width="100%" role="img" aria-label="Накопление расхождений по блокам"><path d="M20 147H900" stroke="#7993a3"/>';
 for(let i=0;i<8;i++){
 const x=66+i*112;
 line+='<text x="'+x+'" y="302" text-anchor="middle" font-size="16">'+(2**i)+'</text>';
 for(let [b,v,o] of a.filter(r=>r[0]===2**i)){
 const h=103*Math.abs(v)/scale, y=v>=0?147-h:147, f=o==='gain'?'#007067':'#ae3f22', u=x+(o==='gain'?-24:24);
 line+='<rect x="'+(u-15)+'" y="'+y+'" width="30" height="'+h+'" fill="'+f+'"/><text x="'+u+'" y="'+(v>=0?y-7:y+h+16)+'" fill="'+f+'" text-anchor="middle" font-size="13">'+v.toFixed(2)+'</text>';
 }}
 el('plot').innerHTML=line+'</svg>';
}
for(let id of ['val','group','unit'])el(id).onchange=draw;
draw();
</script>""".replace('SERIES',json.dumps(series))
report=report.replace('<h2>1.',chart+'<h2>1.',1)
assert '<svg' in report and 'SERIES' not in report
(O/'H176_After.html').write_text(report,encoding='utf8')
shutil.copy2(O/'H176_After.html',downloads/'H176_After.html')
files={p.name:p for p in O.iterdir() if p.is_file() and p.name!='SHA256.txt'}
files.update({'code/'+p.name:p for p in D.glob('*') if p.is_file()})
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest={k:sha(p.read_bytes()) for k,p in sorted(files.items())}
(O/'SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in manifest.items()),encoding='utf8')
z=downloads/'H176_After.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
    for k,p in sorted(files.items()):f.write(p,k)
    f.write(O/'SHA256.txt','SHA256.txt')
with zipfile.ZipFile(z) as f:
    assert f.testzip() is None and all(sha(f.read(k))==v for k,v in manifest.items())
    print('OK',len(f.namelist()),z.stat().st_size,sha(z.read_bytes()))

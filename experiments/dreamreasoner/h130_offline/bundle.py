"""Package H130 results and verify the archive."""
from pathlib import Path
import hashlib,zipfile,sys,json,shutil
import pandas as pd
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
assert json.loads((D/'validation.json').read_text())['models']==20755 and len(pd.read_csv(D/'curves.csv'))==4059 and len(list(D.glob('*.npz')))==11
md=(D/'README.md').read_text(encoding='utf-8')
body=MarkdownIt('commonmark',{'html':False}).enable('table').render(md)
header="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H130 · Объём обучения и асимметрия</title><style>
*{box-sizing:border-box}body{margin:0;color:#142e42;background:#f2f5fa;font:17px/1.53 Segoe UI,Arial,sans-serif}
article{max-width:1100px;padding:4vw 5vw;background:white;margin:auto;border-top:7px solid #08786d}
h1,h2{line-height:1.16;letter-spacing:-.03em}h1{font-size:clamp(29px,4vw,47px);margin:0 0 .7em}
h2{font-size:27px;margin:1.7em 0 .6em;border-top:1px solid #d2e0e7;padding-top:1em}
h1+p{background:#e2f5ef;padding:1.1em 1.3em;border-left:4px solid #08786d;font-size:19px}
table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.35;font-variant-numeric:tabular-nums}
th{background:#16334c;color:white;text-align:left}th,td{padding:10px 9px;border-bottom:1px solid #d5e0e7}
tr:nth-child(even){background:#f1f6fa}div{overflow:auto}li{margin-bottom:8px}strong{color:#075953}
@media print{body{font-size:10pt}article{padding:0}table{font-size:8pt}div{overflow:visible}h2{break-after:avoid}tr{break-inside:avoid}th{color:black}h1+p{font-size:12pt}}
</style><article>"""
def chart():
    z=pd.read_csv(D/'curves.csv')
    z=z.query("plan=='top2' and test=='top2' and route=='cross' and model=='G' and target=='both'")
    svg=['<figure style="margin:2em 0;break-inside:avoid"><svg viewBox="0 0 820 320" style="width:100%" role="img" aria-label="Два лидера при переносе. AUC в Pure растёт с 0,504 до 0,609. В Mixed с 0,494 до 0,462." font-size="16" fill="#16334c">']
    def y(v):return 250-(v-.45)*1050
    def line(x,a,b,c,color,extra=''):
        svg.append(f'<line x1="{x}" y1="{a}" x2="{b}" y2="{c}" stroke="{color}" {extra}/>')
    def label(x,a,t,pos='middle',attrs=''):
        svg.append(f'<text x="{x}" y="{a}" text-anchor="{pos}" {attrs}>{t}</text>')
    label(10,22,'AUC при переносе · две первые позиции K4/V4','start','font-weight="bold"')
    for v in [.45,.5,.55,.60,.65]:
        line(60,y(v),633,y(v),'#536f80' if v==.5 else '#d3e1eb','stroke-dasharray="6 4"' if v==.5 else '')
        label(49,y(v)+5,f'{v:.2f}'.replace('.',','),'end')
    levels=['16','32','64','96','128','full']
    xs=[75,180,285,390,495,625]
    for x,lv in zip(xs,levels):label(x,287,'146–222' if lv=='full' else lv)
    label(340,314,'Обучающих пар на модель')
    for kind,col in [('Pure','#047367'),('Mixed','#ae4c15')]:
        vals=z[z.kind==kind].set_index('level').loc[levels,'mean'].values
        for i,(x,v) in enumerate(zip(xs,vals)):
            if i:line(xs[i-1],y(vals[i-1]),x,y(v),col,'stroke-width="3.5"')
            svg.append(f'<circle cx="{x}" cy="{y(v)}" r="5" fill="{col}"/>')
        label(645,y(v)+6,kind+'  '+f'{v:.3f}'.replace('.',','),'start',f'fill="{col}" font-weight="bold"')
    return ''.join(svg)+'</svg></figure>'
body=body.replace('</p>','</p>'+chart(),1)
assert body.count('<table>')>=4
(D/'H130.html').write_text(header+body.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</article></html>',encoding='utf-8')

files=sorted(f for f in D.rglob('*') if f.is_file() and f.name!='SHA256.txt' and '__pycache__' not in f.parts and 'scratch' not in f.parts)
manifest={f.relative_to(D).as_posix():sha(f) for f in files}
(D/'SHA256.txt').write_bytes(''.join(f'{v}  {k}\n' for k,v in manifest.items()).encode())
out=P/'H130_Offline.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for s in [*manifest,'SHA256.txt']:z.write(D/s,s,compress_type=zipfile.ZIP_STORED if s.endswith(('.npz','.gz')) else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and len(z.namelist())==len(files)+1
    assert all(hashlib.sha256(z.read(s)).hexdigest()==v for s,v in manifest.items())
    assert z.read('SHA256.txt')==(D/'SHA256.txt').read_bytes()
shutil.copyfile(D/'H130.html',P/'H130_Offline.html')
out.with_suffix('.zip.sha256').write_bytes(f'{sha(out)}  {out.name}\n'.encode())
print('verified',out,len(files)+1,out.stat().st_size,sha(out))

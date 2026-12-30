"""Create user-facing offline report and local reproducibility archive."""
import hashlib, zipfile, shutil,sys,json
from pathlib import Path
import pandas as pd
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(D/'H123B_frozen.csv')==json.loads((D/'validated.json').read_text())['frozen_sha256']
def table(name):return pd.read_csv(D/name,low_memory=False)
d=table('pairs.csv.gz')
v=table('predictions.csv.gz')
r=d[d.source.eq('H123A')].merge(v.query("split=='held26' and method=='history' and route=='cross'")[['id','score','delay']],on='id',validate='1:1')
r['selected']=r.goldB.where(r.delay,r.goldA)
r['outcome']='no_change'
for k,x,name in [(1,True,'fixed'),(-1,True,'spoiled'),(1,False,'missed_gain'),(-1,False,'avoided_loss')]:
    r.loc[r.delta.eq(k)&r.delay.eq(x),'outcome']=name
assert (len(r),r.selected.sum(),(r.outcome=='missed_gain').sum(),(r.outcome=='avoided_loss').sum())==(37,23,6,4)
r['uid mode fid kind ref A B goldA goldB C E score delay selected outcome'.split()].to_csv(D/'H123A_decisions.csv',index=False)
a=table('metrics.csv')
a.query("sample in ['primary','held26','available_hidden','all_graded','exact','BF_B']").to_csv(D/'summary.csv',index=False,lineterminator='\n')
html=MarkdownIt('commonmark',{'html':False}).enable('table').render((D/'README.md').read_text(encoding='utf-8'))
header="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H124 · Отсрочка раскрытия токена</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172d40;background:#f4f6fa;font:17px/1.53 Segoe UI,Arial,sans-serif}
article{max-width:1080px;padding:4vw 5vw;background:white;margin:auto;border-top:7px solid #08786d}
h1,h2{line-height:1.16;letter-spacing:-.03em}h1{font-size:clamp(29px,4vw,47px);margin:0 0 .7em}
h2{font-size:27px;margin:1.7em 0 .6em;border-top:1px solid #d2e0e7;padding-top:1em}
h1+p{background:#e2f5ef;padding:1.1em 1.3em;border-left:4px solid #08786d;font-size:19px}
table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.35;font-variant-numeric:tabular-nums}
th{background:#16334c;color:white;text-align:left}th,td{padding:10px 9px;border-bottom:1px solid #d5e0e7}
tr:nth-child(even){background:#f1f6fa}div{overflow:auto}li{margin-bottom:8px}strong{color:#075953}
@media print{body{font-size:10pt}article{padding:0}table{font-size:8pt}div{overflow:visible}h2{break-after:avoid}tr{break-inside:avoid}th{color:black}h1+p{font-size:12pt}}
</style><article>"""
(D/'H124.html').write_text(header+html.replace('<table>','<div><table>').replace('</table>','</table></div>')+'</article></html>',encoding='utf-8')
files=sorted(f for f in D.rglob('*') if f.is_file() and f.name!='SHA256.txt' and '__pycache__' not in f.parts)
manifest={f.relative_to(D).as_posix():sha(f) for f in files}
(D/'SHA256.txt').write_bytes(''.join(f'{v}  {k}\n' for k,v in manifest.items()).encode())
out=P/'H124_Offline.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for s in [*manifest,'SHA256.txt']:z.write(D/s,s)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and len(z.namelist())==len(files)+1
    assert all(hashlib.sha256(z.read(s)).hexdigest()==v for s,v in manifest.items())
    assert z.read('SHA256.txt')==(D/'SHA256.txt').read_bytes()
shutil.copyfile(D/'H124.html',P/'H124_Offline.html')
out.with_suffix('.zip.sha256').write_bytes(f'{sha(out)}  {out.name}\n'.encode())
print('verified',out,len(files)+1,out.stat().st_size,sha(out))

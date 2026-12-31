"""Private local report and checksummed archive. No raw text or prompts are sent to Git."""
import hashlib,zipfile,shutil,json
from pathlib import Path
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
O=Path('out/h179_offline')
downloads=Path.home()/'Downloads'
src=(D/'README.md').read_text('utf8')
style="""body{font:18px/1.53 system-ui,sans-serif;color:#142e40;background:#f6f7fa;margin:auto;max-width:1050px;padding:3vw}h1{font-size:2.1em;line-height:1.13}h2{border-top:2px solid #b6d2d6;padding-top:1em;margin-top:1.7em}a{color:#096875}table{font:16px/1.4 system-ui;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white;display:block;overflow:auto;width:fit-content}td,th{padding:10px;border-bottom:1px solid #d5dadf}th{background:#153952;color:white}body>p:first-of-type{background:#ddf0eb;padding:1em;border-left:5px solid #176a5f}li{margin:0.6em 0}@media print{body{font-size:11pt}table{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}}"""
report='<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H179 · Границы и компенсация</title><style>'+style+'</style><body>'+MarkdownIt().enable('table').render(src)+'</body></html>'
assert report.count('<table>')>=4
(O/'H179.html').write_text(report,encoding='utf8')
shutil.copy2(O/'H179.html',downloads/'H179.html')
files={p.name:p for p in O.iterdir() if p.is_file() and p.name!='SHA256.txt'}
files.update({'code/'+p.name:p for p in D.glob('*') if p.is_file()})
files['h174_joint_risk/novelty_check.py']=D.parent/'h174_joint_risk/novelty_check.py'
files['h144_offline/inventory.py']=Path('out/h144_offline/inventory.py')
files['h104_offline/reader.py']=Path('out/h104_offline/reader.py')
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest={k:sha(p.read_bytes()) for k,p in sorted(files.items())}
(O/'SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in manifest.items()),encoding='utf8')
z=downloads/'H179_Offline.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as f:
    for k,p in sorted(files.items()):f.write(p,k)
    f.write(O/'SHA256.txt','SHA256.txt')
with zipfile.ZipFile(z) as f:
    assert f.testzip() is None and all(sha(f.read(k))==v for k,v in manifest.items())
    print('OK',len(f.namelist()),z.stat().st_size,sha(z.read_bytes()))

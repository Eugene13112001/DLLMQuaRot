"""Build the offline report and a self-checking archive."""
from audit import *
import platform, mistune, scipy
from verify import verify
def release():
    verify()
    here=Path(__file__).resolve().parent
    files=[DL/'h144_summary.zip',DL/'h180_ab.zip',
           Path('out/h168_final/states.csv'),Path('out/h168_diagnostics/jobs.json.gz'),
           Path('out/h149_offline/traces.csv'),Path('out/h176_after/traces.csv.gz')]
    files.extend(W/name for name in ['AB_contexts.csv','inventory.csv','history.bin','choice.bin',
                                   'pilot_replay.jsonl.gz','pilot_jobs.csv','pilot_states.csv'])
    files.extend(H/(name+'.csv.gz') for name in ['inputs180','inputs144','inputs168','all168_layers'])
    env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
             scipy=scipy.__version__,orjson=j.__version__,mistune=mistune.__version__)
    manifest={str(f).replace(str(DL),'Downloads'):filehash(f) for f in files}
    (O/'inputs.json').write_bytes(j.dumps(dict(versions=env,sha256=manifest),option=j.OPT_INDENT_2))
    md=(here/'README.md').read_text(encoding='utf-8')
    render=mistune.create_markdown(plugins=['table'])
    html="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>H182 · Проекции K и V</title><style>
body{margin:4vw auto;max-width:950px;padding:0 18px;font:17px/1.6 system-ui;color:#172939}
h1,h2{line-height:1.2;color:#123454}h2{border-top:2px solid #c7dbe0;padding-top:1em;margin-top:1.7em}
strong{color:#00665e}table{border-collapse:collapse;font-size:15px;width:100%;display:block;overflow:auto}
td,th{padding:.55em .75em;text-align:right;border-bottom:1px solid #ccd}
td:first-child,th:first-child{text-align:left}th{background:#113651;color:white}tr:nth-child(even){background:#f1f7f8}
li{margin-bottom:.55em}@media print{body{font-size:11pt}tr,h2{break-inside:avoid}h2{break-after:avoid}}
</style><body>"""+render(md)+'</body></html>'
    assert html.count('<table>')==4 and '0,02665' in html
    (O/'H182.html').write_text(html,encoding='utf-8')
    (DL/'H182.html').write_bytes((O/'H182.html').read_bytes())
    payload={f.name:f for f in O.iterdir() if f.is_file() and f.name!='SHA256.txt'}
    payload.update({'code/'+f.name:f for f in here.glob('*.py')})
    payload['README.md']=here/'README.md'
    hashes={k:filehash(v) for k,v in sorted(payload.items())}
    (O/'SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in hashes.items()),encoding='utf-8')
    dest=DL/'H182_Offline.zip'
    tmp=dest.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,f in payload.items():z.write(f,k)
        z.write(O/'SHA256.txt','SHA256.txt')
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for name,digest in hashes.items():assert sha(z.read(name))==digest
    tmp.replace(dest)
    digest=filehash(dest)
    dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n',encoding='ascii')
    print('ZIP verified',dest,len(hashes),digest)
if __name__=='__main__':release()

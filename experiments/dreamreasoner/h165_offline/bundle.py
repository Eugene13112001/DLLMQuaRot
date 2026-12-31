"""Run from the repo root after collect.py and analysis.py."""
from collect import D,src,js,lines,hashlib,pd,np
from markdown_it import MarkdownIt
from pathlib import Path
import shutil,zipfile,sys,importlib.metadata as meta
read=lambda name:pd.read_csv(D/name,low_memory=False)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for name,h in js.loads((D/'sources.json').read_bytes()).items():
    exp,rel=name.split('/',1)
    assert sha(D.parent/f'h{exp}_offline'/rel)==h
s=read('branches.csv.gz')
w=s[s.primary & (s.available>=512)]
assert len(s)==s.key.nunique()==3744 and len(w)==954 and w.uid.nunique()==180
assert (w.A_w512_check.sum(),w.B_w512_check.sum())==(225,217)
q=w[w.A_w512_check!=w.B_w512_check]
assert len(q)==112 and (q.A_full_check*q.B_full_check).sum()==109 and (q.A_equal_check*q.B_equal_check).sum()==101
assert (q.delta*(q.B_w512_check-q.A_w512_check)).value_counts().to_dict()=={0:86,1:17,-1:9}
flow=read('flow.csv.gz').query("scope=='primary'").drop_duplicates('pair')
assert len(flow)==295 and sum(flow.delta!=0)==36 and sum((flow.delta!=0)&(flow.initial==flow.delta))==32
assert not ((flow.initial*flow.delta)<0).any()
a=read('mechanism.csv')
assert (a.groupby('pair').accepted_full.min()*a.groupby('pair').rejected_full.min()).sum()==74
assert len(read('sides.csv.gz'))==7488 and len(read('discordant.csv'))==112
e=read('draft_errors.csv')
assert len(e)==33 and e.check_before_fix.sum()==3
z=read('sides.csv.gz')
j=z[z.primary&z.proposal.notna()].drop_duplicates('digest')
assert len(j)==418 and sum(j.transition==1)==4 and sum(j.transition==-1)==3
assert (5588-1692,720-180-144,195-229)==(3896,396,-34)
def build():
    txt=dict(lines(161,'texts'))
    texts={};marks={}
    for name in ['markers.csv.gz','proposals.csv']:
        for r in read(name).itertuples():
            g=r.digest
            assert txt[g][r.char:r.char+len(r.phrase)]==r.phrase
            marks.setdefault(g,[]).append([r.token,r.char,r.phrase,getattr(r,'tag','answer')])
    for g in read('texts.csv').digest:
        assert g[:16] not in texts
        texts[g[:16]]=[txt[g],sorted(marks.get(g,[]))]
    info={str(r.key):[r.pair,r.assessment,r.how] for r in a.itertuples()}
    rows=[]
    for r in s.itertuples():
        rows.append([r.key,r.uid,r.mode,r.kind,r.family,r.primary,r.start,r.different,r.armA,r.armB,r.Adig[:16],r.Bdig[:16],
                    r.gradeA,r.gradeB,r.include,r.no_follow,r.A_w512_check,r.B_w512_check,info.get(r.key)])
    assert len(texts)==1410 and sum(bool(r[-1]) for r in rows)==157
    header=MarkdownIt('commonmark',{'html':False}).enable('table').render((src/'README.md').read_text('utf8'))
    data=js.dumps([rows,texts]).decode().replace('<','\\u003c')
    page=(src/'viewer.html').read_text('utf8').replace('<!--REPORT-->',header).replace('/*PAYLOAD*/',data)
    (D/'H165.html').write_text(page,encoding='utf8')
build()
for name in ['README.md','analysis.py','collect.py','bundle.py','viewer.html']:
    shutil.copyfile(src/name,D/name)
(D/'versions.json').write_bytes(js.dumps({'python':sys.version,**{x:meta.version(x) for x in ['numpy','pandas','tokenizers','orjson','markdown-it-py']}}))
files=sorted(f for f in D.iterdir() if f.is_file() and f.name not in ['analysis.log','SHA256.txt'])
manifest=D/'SHA256.txt'
manifest.write_text(''.join(f'{sha(f)}  {f.name}\n' for f in files),encoding='utf8')
archive=D.parent/'H165_Offline.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in files+[manifest]:z.write(f,f.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for line in z.read('SHA256.txt').decode().splitlines():
        assert hashlib.sha256(z.read(line[66:])).hexdigest()==line[:64]
print(archive,archive.stat().st_size,sha(archive),'verified',len(files)+1)

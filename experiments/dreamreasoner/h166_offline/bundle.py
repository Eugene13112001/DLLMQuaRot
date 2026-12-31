"""Package and check actual H166 outputs. No source texts are committed to Git."""
from pathlib import Path
import orjson as js,pandas as pd,hashlib,gzip,zipfile,shutil,sys,importlib.metadata
from markdown_it import MarkdownIt
D=Path.cwd()/'out'/'h166_offline'
src=Path(__file__).resolve().parent
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for rel,h in js.loads((D/'sources.json').read_bytes()).items():assert sha(D.parent/rel)==h
read=lambda n:pd.read_csv(D/n,low_memory=False)
a=read('all.csv.gz')
assert len(a)==a.key.nunique()==3744 and len(set(a.A_sha)|set(a.B_sha))==1496
assert a[a.family=='order'].groupby('bench').size().to_dict()==dict(aime=3082,omni=343,math=72,lcb=108,train=65)
assert a[a.primary].groupby('bench').size().to_dict()==dict(aime=906,omni=105,math=52,lcb=5)
f=read('shared.csv')
b=f[f.primary&f.open_at_block]
assert (len(f),sum(f.family=='order'),len(b),b.uid.nunique(),b.pair.nunique())==(78,77,24,5,8)
assert (b.A_repair.sum(),b.B_repair.sum(),b.no_follow.sum(),b.strict.sum())==(1,4,0,0)
assert set(b[b.B_repair==1].uid)=={'aime/65'}
for k in 'AB':assert (b[k+'_prefix_done']<b[k+'_block_first']).all()
m=read('review.csv')
assert (m.key.nunique(),m.cue.nunique(),m.digest.nunique())==(48,21,20)
assert m[m.delta!=0].pair.nunique()==4
assert len(read('lcb85.csv'))==128 and len(read('lcb6.csv'))==440
with gzip.open(D.parent/'h161_offline/texts.jsonl.gz') as stream:t=dict(map(js.loads,stream))
refs=read('reading.csv')
notes={}
for r in refs.itertuples():
    assert t[r.digest][r.char:r.stop]==r.marker
    notes.setdefault(r.digest,[]).append([r.t0,r.char,r.stop,r.comment])
phrases={}
for r in read('cues.csv.gz').itertuples():
    if r.rule:phrases.setdefault(r.digest,[]).append([r.token,r.char,r.char+len(r.phrase),'Явное сомнение или отказ от правила'])
pairs={}
for r in f.itertuples():
    pairs[r.key]=[r.end,r.phrase,r.A_stage,r.B_stage,r.timing,r.A_next,r.B_next]
details={str(i):list(dict.fromkeys(g.review)) for i,g in m.groupby('key')}
texts={}
for g in set(a.Adig)|set(a.Bdig):
    assert g[:16] not in texts
    texts[g[:16]]=[t[g],sorted(notes.get(g,[])+phrases.get(g,[]))]
rows=[]
for r in a.itertuples():
    rows.append([r.key,r.uid,r.mode,r.kind,r.bench,r.armA,r.armB,r.Adig[:16],r.Bdig[:16],r.gradeA,r.gradeB,r.include,r.bl,r.different,
               pairs.get(r.key),details.get(r.key),r.primary,r.family,r.A_equal_rule,r.B_equal_rule])
assert len(texts)==1410 and sum(bool(r[15]) for r in rows)==48
payload=js.dumps([rows,texts]).decode().replace('<','\\u003c')
body=MarkdownIt('commonmark',{'html':False}).enable('table').render((src/'README.md').read_text('utf8'))
html=(src/'viewer.html').read_text('utf8').replace('<!--REPORT-->',body).replace('/*DATA*/',payload)
(D/'H166.html').write_text(html,encoding='utf8')
for name in ['README.md','analysis.py','bundle.py','checks.py','reading.txt','review.txt','viewer.html']:
    shutil.copyfile(src/name,D/name)
(D/'versions.json').write_bytes(js.dumps({'python':sys.version,**{n:importlib.metadata.version(n) for n in ('pandas','numpy','orjson','markdown-it-py','tokenizers')}}))
manifest=D/'SHA256.txt'
files=sorted(p for p in D.iterdir() if p.is_file() and p!=manifest)
manifest.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files),encoding='utf8')
archive=D.parent/'H166_Offline.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in files+[manifest]:z.write(p,p.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for line in z.read('SHA256.txt').decode().splitlines():
        assert hashlib.sha256(z.read(line[66:])).hexdigest()==line[:64]
print('Validated',len(rows),'comparisons,',len(texts),'texts,',len(b),'pre-existing shared errors,',len(files)+1,'files')
print(archive,archive.stat().st_size,sha(archive))

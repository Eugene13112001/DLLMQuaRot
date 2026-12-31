"""H167. Run from repository root with H160-166 snapshots. No solution execution."""
from pathlib import Path
import orjson as js, pandas as pd,numpy as np,hashlib,gzip,re,math,sys
from collections import Counter
from tokenizers import Tokenizer
from functools import lru_cache
if not __debug__:raise RuntimeError('Assertions required')
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
base=Path.cwd()/'out'
out=base/'h167_offline'
out.mkdir(exist_ok=True)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
refs={}
def source(i,name):
    f=base/f'h{i}_offline'/name
    h=sha(f)
    if i!=150:
        assert h=={x[66:]:x[:64] for x in (f.parent/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[name]
    else:assert h=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
    refs[str(f.relative_to(base).as_posix())]=h
    return f
def read(i,n):return pd.read_csv(source(i,n),low_memory=False)
def lines(i,n):
    with gzip.open(source(i,n+'.jsonl.gz')) as f:
        for x in f:yield js.loads(x)
def save(t,name):
    pd.DataFrame(t).to_csv(out/name,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.10g',
        compression=dict(method='gzip',mtime=0,compresslevel=3) if name.endswith('.gz') else None)

import zipfile,io
def archive(i,h):
    f=Path.home()/'Downloads'/f'h{i}_summary.zip'
    assert sha(f)==h
    refs[f.name]=h
    return zipfile.ZipFile(f)
z=archive(162,'41c75322c5a2a23590edcb7816a14d0ece81dd4503c4c33066fd36bd0192e90b')
y=archive(163,'71fe683e58c0192443477ba4bbc50833c0b63f28d62d5a9ad6d7734064a4d3bd')
jobs={a['job']:a for a in map(js.loads,gzip.GzipFile(fileobj=z.open('input/jobs.jsonl.gz')))}
allrows=read(166,'all.csv.gz')
s=allrows[allrows.primary].copy()
s['id']=s.key.astype(int)
f=pd.read_csv(y.open('graded.csv')).merge(s[['id','uid','mode','kind','delta','outcome','Adig','Bdig','A_sha','B_sha','bl','different','pair','step']],on=['id','uid','mode','kind','delta'],validate='1:1')
assert len(jobs)==2243 and len(f)==f.job.nunique()==1068 and (f.offset==f.bl).all() and (f.trace==f.A_sha).all()
assert (f.status=='PASS').all()
raw=pd.read_csv(y.open('records_all.csv'),low_memory=False)
def forecast(a,pos):return a['tokens'][a['hidden'].index(pos)]
def history(a):return (a['prompt_ids']+a['prefix_ids'])[a['true_prompt_length']:]
def save_refs(name):
    (out/name).write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))

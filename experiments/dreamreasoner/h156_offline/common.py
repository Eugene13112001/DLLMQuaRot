from pathlib import Path
import os,sys,zipfile,hashlib,gzip,itertools,json,orjson as js
import numpy as np,pandas as pd
from collections import Counter,defaultdict
D=Path(__file__).resolve().parent
os.chdir(D)
P=Path.home()/'Downloads'
refs={}
def sha(b):return hashlib.sha256(b).hexdigest()
def src(h,k):
 d=D.parent/('h%d_offline'%h)
 f=d/k
 digest=sha(f.read_bytes())
 assert digest=={s[66:]:s[:64] for s in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[k]
 refs[str(h)+'/'+k]=digest
 return f
def save(a,n):pd.DataFrame(a).to_csv(n,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0,'compresslevel':2} if n.endswith('gz') else None)
def get(n):return pd.read_csv(n,low_memory=False)
def lines(p):return map(js.loads,gzip.open(p))

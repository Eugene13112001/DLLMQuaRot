from pathlib import Path
import orjson as js,gzip,pandas as pd,numpy as np,re,os,math
from functools import lru_cache
os.chdir(Path(__file__).resolve().parent)
def load(p):return dict(map(js.loads,gzip.open(p)))
def save(a,k):pd.DataFrame(a).to_csv(k,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if k.endswith('.gz') else None)
u=pd.read_csv('all.csv.gz')
v=pd.read_csv('index.csv')
T=load('texts.jsonl.gz')
t=[T[g] for g in v.digest]
notes={}
for l in Path('notes.txt').read_text(encoding='utf-8-sig').splitlines():
 if not l:continue
 ids,cat,needle,msg=l.split('|')
 for i in map(int,ids.split()):
  assert i not in notes
  notes[i]=(cat,needle,msg)
def compact(s):return re.sub(r'\s','',s).lower()
@lru_cache(None)
def loc(i):
 m=[a.start() for a in re.finditer(r'\S',t[i])]
 return compact(t[i]),m
def matches(i,s):
 raw,m=loc(i);k=compact(s)
 return [(m[x.start()],m[x.end()-1]+1) for x in re.finditer(re.escape(k),raw)]
def snippet(i,p,n=67):return ' '.join(t[i][max(p-n,0):p+n].split())
early={i:pat for line in Path('earlier.txt').read_text(encoding='utf-8-sig').splitlines() if line for ids,pat in [line.split('|')] for i in map(int,ids.split())}

selected=load('selected.jsonl.gz')
@lru_cache(None)
def ends(i):
 # Tokenizer is byte-level BPE. Map UTF-8 bytes back to the exact original IDs without retokenizing.
 from tokenizers import Tokenizer
 global tk,dec
 if 'tk' not in globals():
  tk=Tokenizer.from_file('../h150_offline/tokenizer.json')
  keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
  rest=[j for j in range(256) if j not in keep]
  dec=dict(zip(map(chr,keep+list(range(256,256+len(rest)))),keep+rest))
 b=[bytes(dec[ch] for ch in tk.id_to_token(x)) for x in selected[i]]
 assert b''.join(b).decode(errors='replace')==t[i],i
 return np.cumsum(list(map(len,b)))
def where(i,p):
 j=len(t[i][:p].encode())
 return int(np.searchsorted(ends(i),j,side='right'))

"""Recheck raw candidate paths and store the two-step windows plus all policy departures."""
from pathlib import Path
import orjson as js, pandas as pd, hashlib, gzip, zipfile, shutil
from collections import defaultdict, Counter
from sources import alljobs, P
D=Path(__file__).resolve().parent
R=D.parent/'h138_offline'
def sha(b):return hashlib.sha256(b).hexdigest()
M={s[66:]:s[:64] for s in (R/'SHA256.txt').read_text().splitlines()}
files=['at_plus1.csv.gz','inventory.csv','matches.jsonl.gz','timing.csv','blocks.jsonl.gz','teacher.csv','sources.json']
for name in files:
    assert sha((R/name).read_bytes())==M[name]
    shutil.copyfile(R/name,D/name)
(D/'inputs.json').write_bytes(js.dumps({s:M[s] for s in files}))
iv=pd.read_csv(D/'inventory.csv').set_index('key')
want=defaultdict(dict)
for v in map(js.loads,gzip.open(D/'matches.jsonl.gz')):
    k,n=v[:2];want[k][n]=v
print('checking',len(want),'paths',sum(map(len,want.values())),'matches',flush=True)
z=zipfile.ZipFile(P/'h123a.zip')
assert sha((P/'h123a.zip').read_bytes())==js.loads((D/'sources.json').read_bytes())['h123a.zip']
seen=set();count=0
with gzip.open(D/'windows.jsonl.gz','wb',compresslevel=2) as f:
    for k,data in alljobs(iv,z):
        assert k not in seen and sha(data)==iv.at[k,'sha']
        seen.add(k)
        if k not in want:continue
        targets=want[k];steps={};dg=hashlib.sha256();ed=[];last=-1;endtok=[]
        for n,line in enumerate(gzip.decompress(data).splitlines(),1):
            v=js.loads(line)
            if isinstance(v,list):b,s,q,_,c,h,t,p=v[:8];w=None
            else:
                b,s,q,c,h,t,p=(v[j] for j in ('block','step','q','chosen','hidden','tokens','probs'))
                w=v.get('written',v.get('committed_tokens'))
            natural=[t[h.index(i)] for i in c]
            if w is None:w=natural
            if n in targets:
                _,_,bb,ss,ph,code,cc,ww,qq,e0,e1=targets[n]
                assert (b,s,dg.hexdigest(),sha(js.dumps([h,t,p])),c,w,q,len(ed))==(bb,ss,ph,code,cc,ww,qq,e0)
            if n in targets or n-1 in targets:steps[str(n)]=[b,s,h,t,p,q,c,w]
            if set(q)!=set(c) or w!=natural:ed.append([n,c,w])
            dg.update(js.dumps([b,s,q,c,h,t,p,w]))
            if b!=last:endtok=[];last=b
            endtok.extend(zip(c,w))
        assert all(r[-1]==len(ed) for r in targets.values())
        if iv.at[k,'src']!='H123A':assert dg.hexdigest()==iv.at[k,'path']
        f.write(js.dumps([k,n,dg.hexdigest(),ed,steps,last,sorted(endtok)])+b'\n')
        count+=1
        if count%100==0:print('verified',count,'/',len(want),flush=True)
assert len(seen)==len(iv) and count==len(want)
print('Verified',count,'of',len(iv))

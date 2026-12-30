"""Independently collect all matching decisions for the 304 shifted H138 anchors."""
from pathlib import Path
import orjson as js, pandas as pd, hashlib, gzip, zipfile, shutil
from collections import defaultdict
from sources import alljobs,P
D=Path(__file__).resolve().parent
R=D.parent/'h138_offline'
def sha(b):return hashlib.sha256(b).hexdigest()
M={s[66:]:s[:64] for s in (R/'SHA256.txt').read_text().splitlines()}
for name in ['prior.jsonl.gz','joined_predictions.csv']:
    assert sha((R/name).read_bytes())==M[name]
    shutil.copyfile(R/name,D/name)
(D/'shift_inputs.json').write_bytes(js.dumps({s:M[s] for s in ['prior.jsonl.gz','joined_predictions.csv']}))
prior={(k,n):(b,s,ph,cur) for k,n,b,s,ph,prev,cur in map(js.loads,gzip.open(D/'prior.jsonl.gz'))}
iv=pd.read_csv(D/'inventory.csv').set_index('key')
a=pd.read_csv(D/'timing.csv').set_index('id')
wanted=defaultdict(lambda:defaultdict(set))
for r in pd.read_csv(D/'joined_predictions.csv').itertuples():
    w=a.loc[r.id];b,s,ph,u=prior[w.left,w.ln]
    assert w.ln==w.rn
    wanted[r.uid,r.mode,iv.at[w.left,'platform']][w.ln].add((ph,sha(js.dumps([b,s,*u[:3],u[-1]]))))
def row(line):
    v=js.loads(line)
    if isinstance(v,list):b,s,q,_,c,h,t,p=v[:8];w=None
    else:
        b,s,q,c,h,t,p=(v[j] for j in ('block','step','q','chosen','hidden','tokens','probs'))
        w=v.get('written',v.get('committed_tokens'))
    if w is None:w=[t[h.index(i)] for i in c]
    return [b,s,h,t,p,q,c,w]
z=zipfile.ZipFile(P/'h123a.zip');count=0
with gzip.open(D/'shiftwindows.jsonl.gz','wb',compresslevel=2) as f:
    for k,data in alljobs(iv,z):
        cand=wanted.get((iv.at[k,'uid'],iv.at[k,'mode'],iv.at[k,'platform']))
        if not cand:continue
        assert sha(data)==iv.at[k,'sha']
        lines=gzip.decompress(data).splitlines()
        possible={n for n,states in cand.items() if n<=len(lines) and sha(js.dumps(row(lines[n-1])[:6])) in {u[1] for u in states}}
        if not possible:continue
        steps={};dg=hashlib.sha256();ed=[];last=-1;endtok=[];hits=[]
        for n,line in enumerate(lines,1):
            b,s,h,t,p,q,c,w=x=row(line)
            if n in possible and (dg.hexdigest(),sha(js.dumps(x[:6]))) in cand[n]:
                hits.append([n,dg.hexdigest()]);steps[str(n)]=x
            if str(n-1) in steps and n-1 in possible:steps[str(n)]=x
            if set(q)!=set(c) or w!=[t[h.index(i)] for i in c]:ed.append([n,c,w])
            dg.update(js.dumps([b,s,q,c,h,t,p,w]))
            if b!=last:endtok=[];last=b
            endtok.extend(zip(c,w))
            if n>=max(possible) and not hits:break
        if not hits:continue
        if iv.at[k,'src']!='H123A':assert dg.hexdigest()==iv.at[k,'path']
        f.write(js.dumps([k,n,dg.hexdigest(),ed,steps,last,sorted(endtok),hits])+b'\n')
        count+=1
        if count%100==0:print('verified',count,flush=True)
print('shifted complete',count)

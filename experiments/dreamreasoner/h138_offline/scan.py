"""Audit observed actions at +1 in all accessible H123 source traces and H123-A."""
from pathlib import Path
import orjson as js,hashlib,zipfile,gzip,sys,shutil,io
import pandas as pd
from collections import defaultdict, Counter
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
def sha(b):return hashlib.sha256(b).hexdigest()
refs={}
def src(n,k):
    folder=D.parent/f'h{n}_offline';f=folder/k
    tbl={s[66:]:s[:64] for s in (folder/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    b=f.read_bytes();assert sha(b)==tbl[k]
    refs[str(n)+'/'+k]=tbl[k]
    return f
for k in ['blocks.jsonl.gz','control.jsonl.gz','timing.csv','controls_annotated.csv','vocab.json','teacher.csv','extra_contrasts.csv']:
    shutil.copyfile(src(137,k),D/k)
x=pd.read_csv(D/'timing.csv')
iv=pd.read_csv(src(123,'input/traces.csv')).set_index('key')
a=pd.read_csv(src(123,'input/sources.csv')).set_index('key')
iv['grade']=a.grade
for r in pd.read_csv(src(116,'results/traces.csv')).itertuples():
    if r.primary and not r.conditional and not r.grade_conflict:iv.at['115:'+r.tag,'grade']=r.native
z=zipfile.ZipFile(P/'h123a.zip');assert sha((P/'h123a.zip').read_bytes())==js.loads(src(137,'sources.json').read_bytes())['h123a.zip']
refs['h123a.zip']=sha((P/'h123a.zip').read_bytes())
meta=pd.read_csv(io.BytesIO(z.read('per_id.csv')))
grades=pd.read_csv(src(137,'arms.csv')).set_index(['id','arm'])
ctrl=x[x.source=='H94'].set_index('fid')
for r in meta.itertuples():
    w=ctrl.loc[r.fid];key='123A:'+r.fid+'_'+r.arm
    iv.loc[key,['uid','mode','platform','src','complete','sha','grade']]=[r.uid,w['mode'],'H200','H123A',1,r.trace_sha,grades.at[(w.id,r.arm),'score']]
iv.loc[iv.complete!=1,'grade']=float('nan')
maps=defaultdict(set);want=defaultdict(set)
m={i:(l,h) for i,l,h in map(js.loads,gzip.open(D/'blocks.jsonl.gz'))}
for r in x.itertuples():
    for key,n,t in [(r.left,r.ln,m[r.id][0]),(r.right,r.rn,m[r.id][1])]:
        want[key].add(n)
        maps[r.uid,r.mode,r.bl].add(sha(js.dumps(t[1][:3])))
sys.path.insert(0,str(D.parent/'h104_offline'))
from sources import alljobs
seen=set();rows=[];matches=[];by=defaultdict(dict)
for (u,q,b),keys in maps.items():by[u,q][b]=keys
for k,raw in alljobs(iv,z):
    assert k not in seen and sha(raw)==iv.at[k,'sha'],k
    seen.add(k);u,q=iv.at[k,'uid'],iv.at[k,'mode'];idx=by[u,q]
    if not idx:continue
    prev=None;dg=hashlib.sha256();mw=want[k];n=0;ed=0;hits=[]
    for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
        v=js.loads(line)
        if isinstance(v,list):b,s,o,_,c,h,t,p=v[:8];w=None
        else:
            b,s,o,c,h,t,p=(v[j] for j in ('block','step','q','chosen','hidden','tokens','probs'))
            w=v.get('written',v.get('committed_tokens'))
        natural=[t[h.index(j)] for j in c]
        if w is None:w=natural
        cur=[h,t,p,c,w,o]
        if n in mw:rows.append([k,n,b,s,dg.hexdigest(),prev if prev and prev[0]==b else None,cur])
        if b in idx and (code:=sha(js.dumps([h,t,p]))) in idx[b]:
            item=[k,n,b,s,dg.hexdigest(),code,c,w,o,ed];matches.append(item);hits.append(item)
        ed+=int(set(o)!=set(c) or natural!=w)
        dg.update(js.dumps([b,s,o,c,h,t,p,w]))
        prev=[b,s,cur]
    if iv.at[k,'src']!='H123A':assert dg.hexdigest()==iv.at[k,'path'] and n==iv.at[k,'steps'],k
    for item in hits:item.append(ed)
    if len(seen)%200==0:print('checked',len(seen),'forks',len(rows),'matches',len(matches),flush=True)
assert len(seen)==len(iv) and len(rows)==sum(map(len,want.values()))
for name,g in [('prior',rows),('matches',matches)]:
    (D/(name+'.jsonl.gz')).write_bytes(gzip.compress(b''.join(js.dumps(y)+b'\n' for y in g),mtime=0))
iv.assign(relevant=[int(bool(by[u,q])) for u,q in zip(iv.uid,iv['mode'])]).to_csv(D/'inventory.csv',lineterminator='\n')
(D/'sources.json').write_bytes(js.dumps(refs))
print('verified',len(seen),len(rows),len(matches))

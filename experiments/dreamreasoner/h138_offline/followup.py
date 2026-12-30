"""Audit the earliest recorded difference beyond the fork block."""
from cohort import *
from sources import alljobs,P
import zipfile
iv=read('inventory.csv').set_index('key')
u=read('paths.csv').set_index('id')
t=read('timing.csv').set_index('id').loc[u.index]
wanted=set(t.left)|set(t.right)
raw={}
with zipfile.ZipFile(P/'h123a.zip') as z:
    for k,data in alljobs(iv,z):
        if k not in wanted:continue
        assert sha(data)==iv.at[k,'sha']
        raw[k]=data
assert set(raw)==wanted
def post(k,at,bl):
    for n,line in enumerate(gzip.decompress(raw[k]).splitlines(),1):
        if n<at:continue
        v=js.loads(line)
        if isinstance(v,list):b,s,o,_,c,h,a,p=v[:8];w=None
        else:
            b,s,o,c,h,a,p=(v[j] for j in ('block','step','q','chosen','hidden','tokens','probs'))
            w=v.get('written',v.get('committed_tokens'))
        if b<=bl:continue
        if w is None:w=[a[h.index(j)] for j in c]
        yield [b,s,h,a,p,o,c,w]
from itertools import zip_longest
out=[];events=[]
for i,r in t.iterrows():
    dg=hashlib.sha256();label='identical_until_end';j=0;gap=None
    for j,(a,b) in enumerate(zip_longest(post(r.left,r.ln,r.bl),post(r.right,r.rn,r.bl))):
        if a==b:
            dg.update(js.dumps(a));continue
        if a is None or b is None:label='one_ended'
        else:
            gap=min(a[0],b[0])-r.bl-32
            label=next(name for name,v,y in zip(['block','step','masks','predicted_token','confidence','native_order','chosen','written'],a,b) if v!=y)
        events.append([int(i),a,b]);break
    else:
        j=j+1 if dg.hexdigest()!=sha(b'') else 0
    out.append(dict(id=i,uid=r.uid,mode=r['mode'],kind=r.kind,sourceL=iv.at[r.left,'src'],sourceR=iv.at[r.right,'src'],path=u.at[i,'path'],
        effect=u.at[i,'effect'],first=label,common_steps=j,common_sha=dg.hexdigest(),block_distance=gap))
save(out,'after_block.csv')
(D/'first_difference.jsonl.gz').write_bytes(gzip.compress(b''.join(js.dumps(x)+b'\n' for x in events),mtime=0))
d=pd.DataFrame(out)
print(pd.crosstab(d.path,d['first']).to_string())
print(pd.crosstab(d[d.effect!=0].path,d[d.effect!=0]['first']).to_string())

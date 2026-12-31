"""Select native H115 prefixes with no score-based filtering. Hashes only."""
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0,str(Path('out/h144_offline').resolve()))
import inventory as v

out=Path('out/h174_long')
out.mkdir(exist_ok=True,parents=True)
a=pd.read_csv(v.D/'inventory.csv')
a=a[(a.src=='H115') & (a.ready==1) & (a.valid==1) & (a.edits==0) & (a.output_length>=8256)]
a=a[a.prompt_proof=='runtime']
a=a.sort_values(['uid','mode','key']).drop_duplicates(['uid','mode'])
a=a[a.groupby('uid').key.transform('size')==2]
assert a.groupby('uid').ids_sha.nunique().max()==1
a=a.set_index('key')
rows=[]
for k,raw in v.rawstream(set(a.index)):
    r=a.loc[k]
    assert v.sha(raw)==r.sha
    ids,proof,_=v.prompt(k)
    assert proof=='runtime' and v.sha(v.js.dumps(ids))==r.ids_sha
    targets={d+(-(len(ids)+d))%32:d for d in (512,4096,8192)}
    vals={}
    for n,item in enumerate(v.lines(raw),1):
        b,s,q,c,h,t,p,w,_,_=v.unpack(item)
        assert sorted(c)==sorted(q) and w==[t[h.index(i)] for i in c]
        if b in targets:
            assert h==list(range(32)) and len(vals)==b
            prefix=[vals[i] for i in range(b)]
            digest=v.sha(v.js.dumps([ids,prefix,[v.MASK]*32]))
            rows.append(dict(uid=r.uid,key=k,source=r['mode'],target=targets.pop(b),
                             generated=b,prompt=len(ids),cache=len(ids)+b,n=n,step=s,
                             source_sha=r.sha,input_sha=digest))
            if not targets: break
        for j,y in zip(c,w):
            assert b+j not in vals and b+j>=0
            vals[b+j]=y
    assert not targets
d=pd.DataFrame(rows).sort_values(['uid','source','target'])
assert len(d)==3*len(a) and d.groupby('uid').size().eq(6).all()
d.to_csv(out/'h175_long_grid.csv',index=False)
print('Tasks / inputs / unique / 11 per context',d.uid.nunique(),len(d),d.input_sha.nunique(),11*d.input_sha.nunique())
print(d.drop_duplicates('uid').uid.str.split('/').str[0].value_counts())
print(d.groupby('target').input_sha.nunique())

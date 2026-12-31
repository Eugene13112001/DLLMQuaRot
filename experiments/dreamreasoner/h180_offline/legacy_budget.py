"""A separate ledger for legacy decisions with no full BF vector."""
from pathlib import Path
import pandas as pd,orjson as js,gzip,hashlib
O=Path('out/h180_offline')
D=Path('out/h111_offline')
for k in ('events.jsonl.gz','coverage.csv'):
    assert hashlib.sha256((D/k).read_bytes()).hexdigest()+'  '+k in (D/'SHA256.txt').read_text('utf8').splitlines()
iv=pd.read_csv(D/'coverage.csv').set_index('key')
u=[];donors={};sources=[]
for key,events in map(js.loads,gzip.open(D/'events.jsonl.gz')):
    r=iv.loc[key]
    last=max([n for n,b,s,st,g,nat,act,bf in events if act!=nat],default=0)
    assert sum(act!=nat for n,b,s,st,g,nat,act,bf in events)==r.edits
    sources.append(dict(key=key,src=r.src,mode=r['quant'],uid=r.uid,last=last,events=len(events)))
    for n,b,s,st,g,nat,act,bf in events:
        if n>=last and len(act)==1 and (r.complete or r.length>=24576):
            donors[(st,*act[0])]=key
        if r.src!='Rank' or not(g and bf):continue
        q,t=nat[0];j,gap,jt,bt,bq=bf
        u.append([key,r.uid,r['quant'],n,b,st,gap,q,t,j,jt,bq,bt])
d=pd.DataFrame(u,columns='key uid mode n block state gap q tq b tb qb bb'.split())
assert len(d)==21966
for arm,p,t in [('A','q','tq'),('B','b','tb'),('C','q','qb'),('D','b','bb')]:
    d[arm]=[donors.get(k,'') for k in zip(d.state,d[p],d[t])]
d.to_csv(O/'rank_supplement.csv.gz',index=False)
pd.DataFrame(sources).to_csv(O/'legacy_coverage.csv',index=False)
print(d.groupby('mode').size(),(d.gap>0).sum(),d[list('ABCD')].ne('').sum())

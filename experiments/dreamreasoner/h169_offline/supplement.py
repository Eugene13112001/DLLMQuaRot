"""Validate and extend the 88 probes at block boundaries using already recorded suffixes."""
from scan import *
s=pd.read_csv(R/'h155_offline/edits_catalog.csv')
wanted={a['sha'] for a in jobs}
seq={}
for h,ids in map(js.loads,gzip.open(R/'h160_offline/sequences.jsonl.gz')):
    if h in wanted:seq[h]=ids
for part in ['native','edits']:
    lookup=pd.read_csv(R/f'h155_offline/{part}_catalog.csv').set_index('key').sha.to_dict()
    for k,u,m,src,bs,t in map(js.loads,gzip.open(R/f'h155_offline/{part}.jsonl.gz')):
        h=lookup[k]
        if h in wanted:seq[h]=[val for b,ids,times in bs for i,val in enumerate(ids) if i+b>=0]
records=[]
for a in jobs:
    x=js.loads(probe.read(a['id']+'.json'))
    k=a['key'];r=iv[k];b=len(a['prefix_ids'])
    h,t,p,c,w=x['reference']
    bt,bp=x['bf']['tokens'],x['bf']['confidence']
    assert a['index'] in c and t[h.index(a['index'])]==a['written_digit']+15
    assert a['sha'] in seq,a['id']
    ids=seq[a['sha']]
    assert ids[:b]==a['prefix_ids'] and ids[b:b+32]==a['ids'][:len(ids[b:b+32])]
    step=(a['step'],b,h,t,p,bt,bp,c,-1)
    rows=list(assess(k,r,ids,[step],'probe'))
    assert any(z['slot']==a['index'] and z['target']==a['target_digit']+15 for z in rows),a['id']
    for z in rows:
        z.update(probe=a['id'],designated=int(z['slot']==a['index']))
    records.extend(rows)
pd.DataFrame(records).to_csv(O/'all_probes.csv',index=False)
print(len(records),sum(r['designated'] for r in records))
missing=pd.read_csv(O/'missing.csv')
m=missing.merge(pd.read_csv(O/'coverage.csv')[['key','sha']].rename(columns={'key':'same_raw'}),on='sha',how='left')
m.to_csv(O/'source_aliases.csv',index=False)
print(m.groupby('src').same_raw.count())

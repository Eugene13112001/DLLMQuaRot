"""Recover arithmetic labels for legacy Rank from archived block schedules and event decisions.
No invented confidence scores. BF16 is the archived first position, not a reconstruction of its threshold set.
"""
from scan import *
g=defaultdict(dict)
for k,es in map(js.loads,gzip.open(R/'h111_offline/events.jsonl.gz')):
    if k not in iv or iv[k]['src']!='Rank':continue
    for n,b,s,st,gate,nat,act,bf in es:
        if gate and bf:
            g[k][n]=(b,nat[0],bf)
rows=[];logs=[]
for k,uid,m,src,bs,_ in map(js.loads,gzip.open(R/'h155_offline/edits.jsonl.gz')):
    if src!='Rank':continue
    ids=[];times=[]
    for b,t,w in bs:
        for i,u in enumerate(t):
            if b+i>=0:
                assert b+i==len(ids)
                ids.append(u);times.append(w[i])
    assert -1 not in ids
    text=''.join(map(dec,ids))
    end=list(itertools.accumulate(len(dec(t)) for t in ids))
    loc=defaultdict(list)
    for x,l,op,y,truth,val in equations(text):
        start=bisect.bisect_right(end,x.start());pos=bisect.bisect_right(end,x.start(4))
        ops=[i for i in range(start,pos) if 15<=ids[i]<=24]
        if ''.join(str(ids[i]-15) for i in ops)!=str(l)+str(y):continue
        if [15+int(t) for t in str(val)]!=ids[pos:pos+len(str(val))]:continue
        for j,t in enumerate(str(truth)):
            loc[pos+j].append((pos,j,f'{l}{op}{y}',val,truth,15+int(t),ops))
    before=len(rows)
    for n,(b,(q,qt),(f,gap,qf,bt,bq)) in g[k].items():
        for i in sorted({q,f}):
            for pos,j,eq,val,truth,gold,ops in loc.get(b+i,[]):
                assert times[b+i]>=n
                rows.append(dict(uid=uid,mode=m,key=k,step=n,block=b,slot=i,eq=eq,result=val,truth=truth,target=gold,
                    digit=j,pos=pos,q_now=int(i==q),b_now=int(i==f),qt=qt if i==q else qf,bt=bt if i==f else bq,
                    pending=sum(times[u]>=n for u in ops),bf_tie=int(gap==0)))
    logs.append(dict(key=k,uid=uid,mode=m,top_pairs=len(g[k]),arithmetic_top_choices=len(rows)-before))
pd.DataFrame(rows).to_csv(O/'rank_choices.csv',index=False)
pd.DataFrame(logs).to_csv(O/'rank_coverage.csv',index=False)
print(len(logs),sum(map(len,g.values())),len(rows))

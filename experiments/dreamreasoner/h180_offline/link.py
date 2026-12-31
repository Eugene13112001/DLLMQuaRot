"""Join C pilot forks to A/B; verify action labels afresh from H115."""
from pathlib import Path
import pandas as pd,sys,hashlib,orjson as js,gzip
O=Path('out/h180_offline')
sys.path.insert(0,str(Path('out/h144_offline')))
import inventory as v
a=pd.read_csv(O/'pilot_states.csv');s=pd.read_csv(O/'AB_contexts.csv')
w=pd.read_csv(O/'AB_grid.csv')
t=a.merge(s[['key','n','state']],how='left',on=['key','n'])
seen=set()
with gzip.open(O/'pilot_replay.jsonl.gz','wb',compresslevel=2) as f:
    for key,g in t.groupby('key'):
        tag=key[4:];records={x['n']:x for x in v.lines(v.checked('traces/'+tag+'.jsonl.gz'))}
        ids,proof,_=v.prompt(key)
        paths={r.n:r for r in g.itertuples()};out={}
        for n,r in enumerate(v.lines(v.checked('source/'+tag+'.jsonl.gz')),1):
            b,step,q,c,h,tok,p,written,_,_=v.unpack(r)
            if n in paths:
                u=paths[n];teacher=records[n]
                bt=teacher['bf_tokens'];bp=teacher['bf_probs']
                i=h.index(q[0]);j=bp.index(max(bp))
                assert (b,step,h[i],h[j],tok[i],tok[j],bt[i],bt[j])==(u.block,u.step,u.q,u.b,u.tq,u.tb,u.qb,u.bb)
                assert p.count(max(p))==bp.count(max(bp))==1 and max(p+bp)<=.9
                assert sorted(out)==list(range(b))+[b+l for l in range(32) if l not in h]
                prefix=[out[k] for k in range(b)]
                block=[out.get(b+l,v.MASK) for l in range(32)]
                sha=v.sha(js.dumps([ids,prefix,block]))
                seen.add(sha)
                f.write(js.dumps(dict(row=u.row,key=key,n=n,mode=u.mode,uid=u.uid,proof=proof,
                    input_sha=sha,prompt=ids,prefix=prefix,block=block,mask=h,teacher=teacher))+b'\n')
            assert sorted(q)==sorted(c) and written==[tok[h.index(j)] for j in c]
            out.update({b+j:y for j,y in zip(c,written)})
assert len(t)==sum(1 for _ in gzip.open(O/'pilot_replay.jsonl.gz'))
new=t[t.state.isna()]
new[['key','n','uid','depth','row']].merge(w,how='cross').to_csv(O/'AB_extra_for_C.csv',index=False)
print('pilot rows',len(t),'unique input',len(seen),'additional',len(new),'extra evals',len(new)*19)

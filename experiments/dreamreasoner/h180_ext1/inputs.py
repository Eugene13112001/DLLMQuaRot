"""Freeze H180 A/B inputs locally. No prompts or hidden data go into git."""
from pathlib import Path
import sys, gzip, csv, hashlib, collections, json, zipfile
import orjson as js
D=Path(__file__).resolve().parents[3]
O=D/'out/h180_offline'
sys.path.insert(0,str(D/'out/h144_offline'))
import inventory as v

def read(name):
    f=O/name
    assert v.hashed(f)+'  '+name in (O/'SHA256.txt').read_text().splitlines()
    with (gzip.open if name.endswith('.gz') else open)(f,'rt',encoding='utf8') as fp:
        return list(csv.DictReader(fp))

def spec(r):return r['quant'],r['old_KV'],r['recent_KV']
def key(r):return r['key'],r['n'],r['uid'],r['depth'],r['pilot']
ctx=read('AB_contexts.csv')
grid=read('AB_grid.csv')
queue=read('AB_queue.csv.gz')
assert len(ctx)==1674 and len(grid)==19 and len(queue)==31806
assert {(key(r),spec(r)) for r in queue}=={(key(r),spec(g)) for r in ctx for g in grid}
wanted=collections.defaultdict(dict)
for i,r in enumerate(ctx):
    wanted[r['key']][int(r['n'])]=(str(i).zfill(4),r)
data=[]
for count,(k,steps) in enumerate(wanted.items(),1):
    tag=k[4:]
    ids,proof,ph=v.prompt(k)
    src=v.checked('source/'+tag+'.jsonl.gz')
    ss=v.sha(src)
    bf={e['n']:e for e in v.lines(v.checked('traces/'+tag+'.jsonl.gz')) if e['n'] in steps}
    assert set(bf)==set(steps) and proof in ('runtime','own')
    out={}
    for n,line in enumerate(v.lines(src),1):
        b,s,q,c,h,t,p,w,*_=v.unpack(line)
        assert sorted(q)==sorted(c) and w==[t[h.index(j)] for j in c]
        if n in steps:
            job,r=steps[n]
            e=bf[n]
            assert r['source_sha']==ss and r['ids_sha']==v.sha(js.dumps(ids)) and len(ids)==int(r['prompt_n'])
            assert r['state']==e['state'] and r['uid']==v.iv[k]['uid'] and r['mode']==v.iv[k]['mode']
            assert (b,s,len(h))==(int(r['block']),int(r['step']),int(r['masks']))
            assert [b,s,q,h,t,p]==[e['block'],e['step'],[e['qpos']],e['hidden'],e['tokens'],e['probs']]
            assert sorted(out)==list(range(b))+[b+j for j in range(32) if j not in h]
            prefix=[out[j] for j in range(b)]
            block=[out.get(b+j,v.MASK) for j in range(32)]
            assert [[j,y] for j,y in enumerate(block) if y!=v.MASK]==e['visible']
            data.append(dict(job=job,uid=r['uid'],key=k,n=n,mode=r['mode'],step=s,state=e['state'],
                pilot=r['pilot']=='True',fold=int(r['fold']),depth=int(r['depth']),source_sha=ss,
                prompt_ids=ids,true_prompt_length=len(ids),prompt_sha=ph,proof=proof,prefill=len(ids)//32*32,
                block_ids=block,prefix_ids=prefix,position_start=b+len(ids),mask_id=v.MASK,
                input_sha=v.sha(js.dumps([ids,prefix,block])),hidden=h,tokens=t,probs=p,qpos=q[0],
                bf_tokens=e['bf_tokens'],bf_probs=e['bf_probs'],origin=e['origin']))
        if n==max(steps):break
        for j,y in zip(c,w):
            assert b+j not in out
            out[b+j]=y
    if count%100==0:print(count,len(data),flush=True)
assert len(data)==1674 and sum(x['pilot'] for x in data)==40
data.sort(key=lambda x:(not x['pilot'],x['position_start'],x['job']))
raw=b''.join(js.dumps(r)+b'\n' for r in data)
dest=O/'AB_inputs.jsonl.gz'
dest.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))
print('Frozen',len(data),'unique inputs',len({a['input_sha'] for a in data}),dest.stat().st_size,v.hashed(dest))

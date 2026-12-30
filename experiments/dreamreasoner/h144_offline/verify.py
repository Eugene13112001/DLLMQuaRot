"""Verify the compact replay package offline with no source archives or model load."""
from pathlib import Path
from collections import Counter
import csv,gzip,hashlib,json
import numpy as np
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def pack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False).encode()
def check():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    rows={r['pilot_id']:r for r in csv.DictReader((D/'pilot64.csv').open(encoding='utf-8-sig'))}
    data=list(map(json.loads,gzip.open(D/'replay64.jsonl.gz','rb')))
    with np.load(D/'anchors_bf16.npz',allow_pickle=False) as anchors:
        assert len(rows)==len(data)==len(set(a['pilot_id'] for a in data))==64
        assert Counter((a['mode'],a['kind']) for a in data)=={(q,g):8 for q in 'QK' for g in ('clean','token_only','Pure','Mixed')}
        assert len({a['uid'] for a in data})==32
        same=0
        for a,b in zip(data[::2],data[1::2]):
            assert (a['pair'],a['uid'],a['kind'],a['prompt_ids'])==(b['pair'],b['uid'],b['kind'],b['prompt_ids'])
            assert a['mode']=='Q' and b['mode']=='K'
            assert int(a['input_sha']==b['input_sha'])==int(rows[a['pilot_id']]['same_input'])
            same+=int(a['input_sha']==b['input_sha'])
            if a['input_sha']==b['input_sha']:
                assert a['bf_tokens']==b['bf_tokens'] and a['bf_probs']==b['bf_probs']
        for a in data:
            k=a['pilot_id'];r=rows[k]
            assert a['key']==r['key'] and a['mode']==r['mode'] and a['kind']==r['kind']
            ids=a['prompt_ids'];m=a['mask_id'];p=len(ids);pref=a['prefill']
            assert pref==p//32*32 and m not in ids and sha(pack(ids))==r['ids_sha']
            seq=ids[:]+[m]*(a['position_start']+32-p)
            assert len(a['history'])+1==a['n']==int(r['n'])
            offset=pref;step=1
            for b,s,c,w in a['history']:
                assert s==step and p+b==offset and len(w)==len(c)>0 and m not in w
                for j,v in zip(c,w):
                    assert 0<=j<32 and seq[offset+j]==m
                    seq[offset+j]=v
                step+=1
                if m not in seq[offset:offset+32]:offset+=32;step=1
            assert offset==p+a['block']==a['position_start'] and step==a['step']
            active=seq[offset:]
            assert active==a['block_ids'] and seq[p:offset]==a['prefix_ids']
            assert sha(pack([ids,seq[p:offset],active]))==a['input_sha']
            h=[j for j,x in enumerate(active) if x==m]
            assert h==a['hidden'] and len(h)>=3 and int(r['prior'])==0
            ctx=hashlib.sha256(pack(ids))
            for u in range(pref,offset,32):
                ctx.update(pack([u-p,[[i,seq[u+i]] for i in range(max(p-u,0),32)]]))
            assert sha(pack([ctx.hexdigest(),offset-p,[[i,v] for i,v in enumerate(active) if v!=m],h]))==a['context']==r['context']
            t,y=a['q_tokens'],a['bf_tokens'];q,z=a['q_probs'],a['bf_probs']
            assert len(h)==len(t)==len(y)==len(q)==len(z)
            assert sha(pack([h,t,q,[a['qpos']]]))==r['qhash'] and sha(pack([y,z]))==r['bfhash']
            assert q.count(max(q))==z.count(max(z))==1
            i=q.index(max(q));j=z.index(max(z))
            assert h[i]==a['qpos'] and h[j]==a['bfpos'] and max(q)<=.6 and max(q)-sorted(q)[-2]<=.02
            assert ('clean','token_only','Pure','Mixed')[2*(i!=j)+int(t[i]!=y[i] or t[j]!=y[j])]==a['kind']
            if a['anchor']:
                w=anchors[k];ref=a['anchor']
                assert ref['layers']==[8,17,26,35] and w.shape==(4,len(ref['positions']),4096)
                assert w.dtype==np.dtype('<u2') and sha(w.tobytes())==ref['sha256']
                assert a['qpos'] in ref['positions'] and a['bfpos'] in ref['positions']
        print('Replay OK',len(data),'unique contexts',len(set(a['input_sha'] for a in data)),'same pairs',same,'anchors',len(anchors.files))
    if (D/'SHA256.txt').exists():
        for l in (D/'SHA256.txt').read_text().splitlines():
            h,n=l.split('  ',1)
            assert sha((D/n).read_bytes())==h,n
        print('Manifest OK')
if __name__=='__main__':check()

"""Build a self-contained offline replay tape and K4/V4 witness slices for the selected 64."""
from inventory import *
import numpy as np
from compare import read
x=read('pilot64.csv')
wanted={r.key:r for r in x.itertuples()}
assert len(wanted)==64
sha82=js.loads(z82.read('manifest.json'))
meta64={a['job']['key']:a for a in js.loads((U/'index.json').read_bytes())}
saved={};witness={}
checks=[]
def capture(k,r,a):
    if not r.has_anchor:return None
    if r.src=='H82':
        root=base+'results/'+k+'/'
        def get(f):
            v=z82.read(root+f);assert sha(v)==sha82[root+f];return v
        meta=js.loads(get('meta.json'))
        cap=a['capture'];positions=cap['positions'];offset=cap['offset'];size=cap['bytes']
    else:
        assert r.src=='H64'
        meta=meta64[k]
        def get(f):
            v=(U/k/f).read_bytes();assert sha(v)==meta['sha'][f];return v
        positions=list(range(32));size=4*32*4096*2;offset=size*a['h64_index']
    assert meta['layers']==[8,17,26,35] and size==4*len(positions)*4096*2
    raw=get('hidden.bf16');m=raw[offset:offset+size]
    assert len(m)==size and r.qpos in positions and r.bfpos in positions
    arr=np.frombuffer(m,dtype='<u2').reshape(4,len(positions),4096)
    assert ((arr&0x7f80)!=0x7f80).all() and (arr!=0).any(axis=2).all()
    witness[r.pilot_id]=arr
    return dict(positions=positions,offset=offset,bytes=size,sha256=sha(m),file_sha256=sha(raw),layers=meta['layers']),js.loads(get('result.json'))['token_ids']
for k,raw in rawstream(set(wanted)):
    r=wanted[k];ids,proof,ph=prompt(k)
    assert k not in saved and iv[k]['sha']==sha(raw) and sha(js.dumps(ids))==r.ids_sha
    teacher=None
    if r.src=='H115':
        teacher=next(a for a in lines(checked('traces/'+k[4:]+'.jsonl.gz')) if a['n']==r.n)
    vals={};hist=[];path=hashlib.sha256()
    for n,a in enumerate(lines(raw),1):
        b,s,q,c,h,t,p,w,bt,bp=unpack(a)
        if n==r.n:break
        assert sorted(c)==sorted(q) and w==[t[h.index(i)] for i in c]
        for j,y in zip(c,w):
            assert b+j not in vals
            vals[b+j]=y
        path.update(js.dumps([b,s,q,c,h,t,p,w]))
        hist.append([b,s,c,w])
    assert (b,s,n)==(r.block,r.step,r.n) and q==[r.qpos]
    prefix=[vals[i] for i in range(b)]
    block=[vals.get(b+i,MASK) for i in range(32)]
    assert [i for i,v in enumerate(block) if v==MASK]==h and (len(ids)+b)%32==0
    if teacher is not None:bt,bp=teacher['bf_tokens'],teacher['bf_probs']
    assert sha(js.dumps([h,t,p,q]))==r.qhash and sha(js.dumps([bt,bp]))==r.bfhash
    anchor=capture(k,r,a)
    if anchor:
        anc,seq=anchor
        assert seq[:b]==prefix
        assert all(seq[i]==v for i,v in vals.items() if i<len(seq))
    else:anc=None
    rec=dict(pilot_id=r.pilot_id,pair=r.pair_id,uid=r.uid,key=k,mode=r.mode,source=r.src,kind=r.kind,n=n,
        block=b,step=s,prompt_ids=ids,prompt_sha=ph,prefill=(len(ids)//32)*32,prefix_ids=prefix,
        block_ids=block,mask_id=MASK,hidden=h,position_start=len(ids)+b,history=hist,
        original_history_sha=path.hexdigest(),context=r.context,input_sha=sha(js.dumps([ids,prefix,block])),
        q_tokens=t,q_probs=p,qpos=q[0],bf_tokens=bt,bf_probs=bp,bfpos=r.bfpos,anchor=anc,
        source_sha=sha(raw),reference=r.origin)
    saved[k]=rec
    checks.append(dict(pilot_id=r.pilot_id,key=k,history_steps=len(hist),n_prompt=len(ids),offset=b,
        absolute=len(ids)+b,masked=len(h),prefix_match=int(bool(anchor)),hidden_positions=len(anc['positions']) if anc else 0,
        input_sha=rec['input_sha'],original_history_sha=path.hexdigest(),source_sha=sha(raw),anchor_sha=anc['sha256'] if anc else ''))
    if len(saved)%8==0:print('Extracted',len(saved),'anchors',len(witness))
assert set(wanted)==set(saved)
save('anchors.csv',sorted(checks,key=lambda v:v['pilot_id']))
with gzip.open(D/'replay64.jsonl.gz','wb',compresslevel=5) as f:
    for k in x.key:f.write(js.dumps(saved[k])+b'\n')
np.savez(D/'anchors_bf16.npz',**witness)
meta=dict(mask_symbol='<|MASK|>',mask_id=MASK,block=32,cap=24576,threshold=.9,temperature=0,
          tokenizer_sha=hashed(tfile),model=rt['model'],revision=rt['revision'],torch=rt['torch'],transformers=rt['transformers'],
          h115_gen_sha=rt['gen'],h115_model_code_sha=rt['model_code'],h115_device=rt['device'],calibration_sha=proto64['cal'],
          h64_protocol=proto64,h82_protocol=proto82,required_cache='native K4/V4 plus independent BF16 mirror',
          anchors='K4/V4 decoder outputs before final norm, raw little-endian BF16 as uint16 [4,positions,4096]',
          index='zero-based positions and layers, one-based n and step, block relative to end of prompt',
          pilot_scope='engineering checks only; no model executed offline')
(D/'protocol.json').write_bytes(js.dumps(meta,option=js.OPT_INDENT_2))
print('64 inputs ready',len(witness),'K4 anchors')

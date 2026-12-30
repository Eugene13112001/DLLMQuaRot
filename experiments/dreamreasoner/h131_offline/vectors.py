"""Package selected snapshots without copying whole hidden files. Row order is plan.csv / recovered.csv."""
import numpy as np,pandas as pd,zipfile,hashlib,struct,orjson as js,gzip
from pathlib import Path
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
z=zipfile.ZipFile(Z)
inv=pd.read_csv(D/'inventory.csv').set_index('key')
source=D/'training_inputs';source.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
rawz=Z.open('rb')
def stored_start(info):
    assert info.compress_type==zipfile.ZIP_STORED
    rawz.seek(info.header_offset)
    head=rawz.read(30)
    assert head[:4]==b'PK\x03\x04'
    return info.header_offset+30+sum(struct.unpack('<HH',head[26:]))
for f in ['recovered','plan']:
    t=pd.read_csv(D/(f+'.csv'))
    v=np.zeros((len(t),2,4,4096),dtype='<u2')
    records=[]
    for key,u in t.groupby('key'):
        train=f=='plan'
        if train:
            raw=(H/key/'trace.jsonl.gz').read_bytes()
            (source/(key+'.jsonl.gz')).write_bytes(raw)
            a=np.memmap(H/key/'hidden.bf16',dtype='<u2',mode='r')
            assert a.nbytes==inv.at[key,'bytes']
        else:
            raw=z.read(U+key+'/trace.jsonl.gz')
            info=z.getinfo(U+key+'/hidden.bf16')
            assert info.file_size==inv.at[key,'bytes']
            base=stored_start(info)
        assert sha(raw)==inv.at[key,'sha']
        lines=gzip.decompress(raw).splitlines()
        for r in u.itertuples():
            q=js.loads(lines[r.n-1]);h=q['hidden']
            assert q['block']==r.block and q['step']==r.step and q['q']==[r.A]
            if train:
                assert q['chosen']==[r.A] and q['tokens'][h.index(r.B)]==r.tokB
                start=q['h64_index']*4*32*4096;slots=list(range(32))
                arr=a[start:start+4*32*4096].reshape(4,32,4096)
            else:
                cap=q['capture'];slots=cap['positions']
                rawz.seek(base+cap['offset'])
                arr=np.frombuffer(rawz.read(cap['bytes']),'<u2').reshape(4,len(slots),4096)
            for i,pos in enumerate([r.A,r.B]):v[r.Index,i]=arr[:,slots.index(pos)]
            nxt=js.loads(lines[r.n]);delayed=r.B if q['chosen']==[r.A] else r.A
            j=nxt['hidden'].index(delayed)
            records.append(dict(row=r.Index,state=r.state,chosen=q['chosen'][0],delayed=delayed,token=nxt['tokens'][j],p=nxt['probs'][j],
              pA=q['probs'][h.index(r.A)],pB=q['probs'][h.index(r.B)],tokenA=q['tokens'][h.index(r.A)],tokenB=q['tokens'][h.index(r.B)],
              masks=len(h),sha=sha(v[r.Index].tobytes())))
        if train:del arr,a
    assert (np.any(v!=0,axis=-1)).all() and np.isfinite((v.astype(np.uint32)<<16).view('f')).all()
    pd.DataFrame(records).sort_values('row').to_csv(D/(f+'_states.csv'),index=False)
    np.save(D/(f+'_bf16.npy'),v,allow_pickle=False)
    print(f,v.shape,flush=True)
keys=set(t.key)
prompts=js.loads((H/'prompts.json').read_bytes())
(source/'prompts.json').write_bytes(js.dumps({uid.split('/')[-1]:prompts[uid.split('/')[-1]] for uid in sorted(t.uid.unique())}))
(source/'index.json').write_bytes(js.dumps([r for r in js.loads((H/'index.json').read_bytes()) if r['job']['key'] in keys]))
(source/'protocol.json').write_bytes((H/'protocol.json').read_bytes())

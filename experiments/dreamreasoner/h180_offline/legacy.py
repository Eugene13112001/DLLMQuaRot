from pathlib import Path
import zipfile,io
import inventory as v
def more(iv,seen):
    need=set(iv.index)-seen
    with zipfile.ZipFile(next(v.P.glob('DreamReasoner_H01*/DreamReasoner_data.zip'))) as z:
        with zipfile.ZipFile(io.BytesIO(z.read('Downloads/h31.zip'))) as zz:
            for n in zz.namelist():
                k=n.split('.')[0]
                if n.endswith('jsonl.gz') and '/' not in n and k in need:yield k,zz.read(n)
    # Native controls already occur as exact compressed byte copies in H115.
    bysha={iv.at[k,'sha']:k for k in seen if k.startswith('115:')}
    for k in sorted(need):
        r=iv.loc[k]
        if r.src=='Native':
            other=bysha[r.sha]
            yield k,v.checked('source/'+other[4:]+'.jsonl.gz')
        if r.src=='Rank':
            f=next(v.P.glob('dream_aime90*/'+k+'.jsonl.gz'),None)
            if f:yield k,f.read_bytes()

from pathlib import Path
import numpy as np,pandas as pd,hashlib,gzip,zipfile,orjson as js,json
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
layers=[8,17,26,35]
def sha(b):return hashlib.sha256(b).hexdigest()
refs={}
def src(h,f):
    root=D.parent/f'h{h}_offline'
    man={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    p=root/f
    assert sha(p.read_bytes())==man[f],f
    refs[f'H{h}/'+f]=man[f]
    return p
def read(h,f):return pd.read_csv(src(h,f),low_memory=False)
def save(x,f):
    pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.14g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
def unit(v):
    x=(v.astype(np.uint32)<<16).view('f').astype(float)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def cos(a,b):return (a*b).sum(-1)
def parse(u):
    if isinstance(u,list):bl,s,q,_,c,h,t,p=u[:8];w=None
    else:
        bl,s,q,c,h,t,p=[u[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
        w=u.get('written',u.get('committed_tokens'))
    if w is None:w=[t[h.index(i)] for i in c]
    return bl,s,[h,t,p,c,w,q]

"""CPU, run in dream_h144_pilot59_h200_v1. No model loads."""
import numpy as np
import json, hashlib, io, os
from pathlib import Path
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
files=sorted(Path("results").glob("*/tensors.npz"))
assert len(files)==59
dest=Path("../H181_gram.npz")
assert not dest.exists()
rows=[]
hashes=[]
for i,path in enumerate(files):
    d=path.parent
    meta=json.loads((d/"done.json").read_bytes())
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta["tensors.npz"]
    assert hashlib.sha256((d/"state.json").read_bytes()).hexdigest()==meta["state.json"]
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        for m in "QK":
            a=np.stack([z[m+"_"+name+"_recent"] for name in ("keys","values")])
            assert a.shape==(2,36,2,8,32,128) and np.isfinite(a).all()
            rows.append(a)
            hashes.append([d.name,m,meta["tensors.npz"],meta["state.json"]])
    if i%10==0:print("verified",i+1,flush=True)
A=np.stack(rows)
del rows
out={"index":np.array(hashes)}
for k,ch in enumerate("KV"):
    for role in ["total","round","history"]:
        x=A[:,k,:,0] if role=="total" else A[:,k,:,1] if role=="round" else A[:,k,:,0]-A[:,k,:,1]
        z=x.reshape(len(A),-1)
        for tag,w in [("signed",z),("abs",abs(z))]:
            out[ch+"_"+role+"_"+tag]=w@w.T
with dest.open("xb") as f:np.savez_compressed(f,**out)
print("OK",dest,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())

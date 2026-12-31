"""CPU only. Run inside the ext1 H168 v2 directory. Reduce only the attention columns."""
from pathlib import Path
import gzip, hashlib, io, json, zipfile
import numpy as np

def sha(b):
    return hashlib.sha256(b).hexdigest()

src = Path('input/jobs.json.gz').read_bytes()
assert sha(src) == '473cb3a360d1297c35d5506c508431f1c9c407278ed75d94bc44719b93eb8ec1'
jobs = json.loads(gzip.decompress(src))
assert len(jobs)==88
dst = Path('../H168_diagnostics88.zip')
temp = dst.with_suffix('.part')
columns = ['ops','old','prefix','self','other_masked','ops_masked','ops_visible','block']
meta = {}
nsteps = 0
assert not dst.exists()
with zipfile.ZipFile(temp,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for a in jobs:
        key = a['id']
        d = Path('results')/(key+'_probe')
        h = json.loads((d/'DONE').read_bytes())
        assert set(h)=={'probe.json.gz','meta.json'}
        for name,val in h.items():
            assert sha((d/name).read_bytes())==val
        meta[key] = dict(digests=h,record=json.loads((d/'meta.json').read_bytes()))
        x = json.loads(gzip.decompress((d/'probe.json.gz').read_bytes()))
        assert x['id']==key and x['mode']==a['mode'] and x['uid']==a['uid']
        assert x['quant']['exact_tokens'] and x['quant']['exact_probs'] and x['replayed_digit']
        assert x['ops']==a['operands'] and len(x['layer_tests'])==36
        n,m = len(x['ops']),len(x['old'])
        for mode,seq in x['timeline'].items():
            for idx,t in enumerate(seq):
                nsteps += 1
                w = np.asarray(t.pop('heads'),dtype=np.float32)
                assert w.shape==(36,32,n+m+33) and np.isfinite(w).all()
                b = w[:,:,n+m:-1]
                assert np.allclose(b[:,:,x['ops']],w[:,:,:n])
                masked = [i for i in x['ops'] if t['block'][i]==a['mask_id']]
                visible = sorted(set(x['ops'])-set(masked))
                other = [i for i,u in enumerate(t['block']) if u==a['mask_id'] and i!=a['index'] and i not in masked]
                att = np.stack([w[:,:,:n].sum(2),w[:,:,n:n+m].sum(2),w[:,:,-1],b[:,:,a['index']],
                                b[:,:,other].sum(2),b[:,:,masked].sum(2),b[:,:,visible].sum(2),b.sum(2)],axis=2)
                assert np.max(abs(att[:,:,2]+att[:,:,-1]-1))<.025
                t['attention'] = att.mean(1).tolist()
                t['by_position'] = w.mean((0,1)).tolist()
                t['n_other_masked'] = len(other)
                if idx==0:
                    assert t['block']==a['block_ids']
                    buf = io.BytesIO()
                    np.save(buf,att,allow_pickle=False)
                    z.writestr(key+'_'+mode+'.npy',buf.getvalue())
        z.writestr(key+'.json',json.dumps(x,separators=(',',':'),allow_nan=False))
        if len(meta)%10==0:
            print('Reduced',len(meta),nsteps,flush=True)
    z.writestr('inventory.json',json.dumps(dict(columns=columns,src=sha(src),meta=meta,nsteps=nsteps)))
with zipfile.ZipFile(temp) as z:
    assert z.testzip() is None and len(z.namelist())==265
temp.rename(dst)
print(dst, len(meta), nsteps, dst.stat().st_size, sha(dst.read_bytes()))

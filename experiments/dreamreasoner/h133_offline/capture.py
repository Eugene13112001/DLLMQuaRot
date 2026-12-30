"""Audit all H82-A pre-choice vectors and immediately following captures."""
from common import *
t=read(132,'pairs.csv')
iv=read(131,'inventory.csv').set_index('key')
raw=np.load(src(132,'pairs.npy'))
assert len(t)==745 and all(sha(x.tobytes())==h for h,x in zip(t.sha,raw))
def extract(u):
    a=u['capture'];pos=a['positions'];b=a['offset']
    return dict(zip(pos,np.frombuffer(buf,dtype='<u2',offset=b,count=a['bytes']//2).reshape(4,len(pos),4096).transpose(1,0,2)))
obs=[];mov=[];samples=[];inventory=[]
with zipfile.ZipFile(Z) as z:
    for no,(key,g) in enumerate(t.groupby('key'),1):
        m=iv.loc[key]
        path=U+key+'/'
        tr=z.read(path+'trace.jsonl.gz');buf=z.read(path+'hidden.bf16')
        assert sha(tr)==m.sha and sha(buf)==m.hidden_sha and len(buf)==m.bytes
        assert js.loads(z.read(path+'meta.json'))['layers']==layers
        inventory.append(dict(key=key,trace=m.sha,hidden=m.hidden_sha,n=len(g)))
        lines=gzip.decompress(tr).splitlines()
        for r in g.itertuples():
            u,v=map(js.loads,lines[r.n-1:r.n+1])
            before=extract(u);h=u['hidden'];a,b=r.A,r.B
            assert np.array_equal(np.stack([before[a],before[b]]),raw[r.row])
            assert u['q']==[a] and u['block']==v['block']==r.bl and v['step']==r.step+1 and u['step']==r.step
            ia,ib=h.index(a),h.index(b)
            assert [u['tokens'][ia],u['tokens'][ib]]==[r.a0,r.b0]
            assert ((u['bf_tokens'][ia],u['bf_tokens'][ib])==(r.a0,r.b0))==(r.kind=='Pure')
            c=u['chosen'][0];after=extract(v) if v.get('capture') else {}
            obs.append(dict(row=r.row,observed=c,after_capture=int(bool(after)),bf_first=u['bf_order'][0],strict=int(u['bf_tokens']==u['tokens']),
                            teacher_a=u['bf_tokens'][ia],teacher_b=u['bf_tokens'][ib],full_pre=int(u['capture']['full32'])))
            for j in sorted(set(before)&set(after)&set(v['hidden'])):
                i=h.index(j);k=v['hidden'].index(j)
                x,y=before[j],after[j]
                drift=1-cos(unit(x),unit(y))
                assert np.isfinite(drift).all()
                mov.append(dict(row=r.row,pos=j,slot=len(samples),role='other' if j not in (a,b) else 'deferred',change=int(u['tokens'][i]!=v['tokens'][k]),
                                **{f'drift{l}':val for l,val in zip(layers,drift)}))
                samples.append(np.stack([x,y]))
        if no%80==0:print(no,len(mov),flush=True)
save(obs,'captures.csv');save(mov,'motion.csv.gz');save(inventory,'inventory.csv')
np.save(D/'motion.npy',np.asarray(samples,dtype='<u2'));np.save(D/'pre.npy',raw)
(D/'capture_sources.json').write_bytes(js.dumps(refs))
print(len(obs),pd.DataFrame(obs).after_capture.sum(),len(mov))

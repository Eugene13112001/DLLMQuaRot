"""H125: align time by block and absolute slot, never by confidence rank."""
from pathlib import Path
import os,hashlib,gzip,zipfile,itertools,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import orjson as js,numpy as np,pandas as pd
O=Path(__file__).resolve().parent
R=next(p for p in O.parents if (p/'out/h96_offline').is_dir())/'out'
P=Path.home()/'Downloads'
D=next(P.glob('dream_h64_pilot*'))
Z=zipfile.ZipFile(P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip')
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
sha=lambda b:hashlib.sha256(b).hexdigest()
L=[8,17,26,35]
def checked(exp,name):
    f=R/exp
    m={s[66:]:s[:64] for s in (f/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    assert sha((f/name).read_bytes())==m[name]
    return pd.read_csv(f/name,low_memory=False)
I=checked('h96_offline','input_hashes.csv')
IX={a['job']['key']:a for a in js.loads((D/'index.json').read_bytes())}
assert set(IX)==set(I.query("src=='H64'").key)
assert {s.split('/')[-2] for s in Z.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}==set(I.query("src=='H82'").key)
def scan(r):
    h64=r.src=='H64'
    def get(f):return (D/r.key/f).read_bytes() if h64 else Z.read(U+r.key+'/'+f)
    meta=IX[r.key] if h64 else js.loads(get('meta.json'))
    tr=get('trace.jsonl.gz')
    data=get('hidden.bf16')
    assert sha(data)==r.hidden_sha and len(data)==r.bytes and sha(tr)==r.sha and meta['layers']==L
    buf=np.frombuffer(data,dtype='<u2').reshape(-1,4096)
    offset=events=gates=0
    rows=[];inds=[]
    iterator=enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1)
    for bl,group in itertools.groupby(iterator,key=lambda a:a[1]['block']):
        group=list(group)
        writes={x:(n,a['tokens'][a['hidden'].index(x)]) for n,a in group for x in a['chosen']}
        prev={};hist={}
        for ix,(n,a) in enumerate(group):
            h,t,p,c,q=[a[k] for k in ('hidden','tokens','probs','chosen','q')]
            cap=a.get('capture')
            if cap or a.get('h64_index') is not None:
                slots=cap['positions'] if cap else list(range(32))
                assert (cap['offset'] if cap else a['h64_index']*32*32768)==offset*8192
                assert len(set(slots))==len(slots)
                rank=sorted(range(len(h)),key=lambda i:(-p[i],h[i] not in q,h[i]))
                j,b=rank[:2];f=h.index(a['bf_order'][0])
                gate=int(bl>=32 and len(q)==1 and p[j]<=.6 and p[j]-p[b]<=.02)
                assert bool(gate)==bool(cap or a.get('gate'))
                assert h[j] in slots and h[b] in slots
                bt=a['bf_tokens'];bp=a['bf_probs']
                kind='Same' if j==f else ('Pure' if t[j]==bt[j] and t[f]==bt[f] else 'Mixed')
                if cap:assert kind==a['kind']
                events+=1;gates+=gate
                for rank0,i in enumerate(rank):
                    x=h[i]
                    if x not in slots:continue
                    o=offset+slots.index(x);stride=len(slots)
                    wn,wt=writes[x]
                    assert wn>=n and (wn==n)==(x in c)
                    last=hist.get(x,[])
                    oldp=last[-1][1] if last else p[i]
                    oldt=last[-1][0] if last else t[i]
                    nt=np.nan
                    if wn>n:
                        v=group[ix+1][1]
                        nt=int(v['tokens'][v['hidden'].index(x)]!=t[i])
                    rec=dict(n=n,block=bl,step=a['step'],pos=x,rank=rank0,token=t[i],
                        masks=len(h),p=p[i],top=p[j],gap=p[j]-p[b],mean=np.mean(p),std=np.std(p),
                        oldp=oldp,dp=p[i]-oldp,last_flip=int(oldt!=t[i]),age=len(last),
                        changes=sum(v[0]!=w[0] for v,w in zip(last,last[1:]+[(t[i],p[i])])),
                        gate=gate,kind=kind,tie=int(bp.count(max(bp))>1),teacher=int(i==f),
                        mismatch=int(t[i]!=bt[i]),deferred=int(wn>n),wait=wn-n,
                        revised=int(wt!=t[i]) if wn>n else np.nan,next_change=nt,
                        lag=0,prevp=np.nan,lag_flip=np.nan,prev_n=0)
                    if x in prev:
                        nn,ss,oo,st,vv,tt=prev[x]
                        assert a['step']-ss==n-nn>0
                        rec.update(lag=n-nn,prevp=vv,lag_flip=int(t[i]!=tt),prev_n=nn)
                        inds.append((len(rows),oo,st,o,stride))
                    prev[x]=(n,a['step'],o,stride,p[i],t[i])
                    rows.append(rec)
                offset+=4*len(slots)
            for x,v,w in zip(h,t,p):hist.setdefault(x,[]).append((v,w))
    assert n==r.passes and gates==r.gates and offset==len(buf)
    if not rows:
        assert events==gates==r.bytes==0
        return pd.DataFrame(columns='key n block step pos rank token masks p top gap mean std oldp dp last_flip age changes gate kind tie teacher mismatch deferred wait revised next_change lag prevp lag_flip prev_n depth'.split()+[k+str(l) for k in ['drift','dn','absdn','norm'] for l in L]),0
    f=pd.DataFrame(rows)
    f.insert(0,'key',r.key)
    f['depth']=np.log1p(f.block.clip(lower=0))
    assert f[f.gate.eq(1)&f['rank'].eq(0)].deferred.sum()==r.edits
    assert f[f.gate.eq(1)&f['rank'].eq(0)].revised.sum()==r.flipA
    assert f[f.gate.eq(1)&f['rank'].eq(1)].revised.sum()==r.runner_changed
    out=np.full((len(f),16),np.nan,dtype=float)
    def grab(o,s):
        x=(buf[o[:,None]+s[:,None]*np.arange(4)].astype('uint32')<<16).view('float32')
        norm=np.sqrt(np.einsum('ijk,ijk->ij',x,x))
        assert np.isfinite(norm).all() and (norm>0).all()
        return x/norm[:,:,None],np.log(norm)
    for k in range(0,len(inds),128):
        ii,o,s,a,b=np.array(inds[k:k+128]).T
        x,h=grab(o,s);y,j=grab(a,b)
        drift=1-np.einsum('ijk,ijk->ij',x,y).clip(-1,1)
        out[ii]=np.hstack([drift,j-h,np.abs(j-h),j])
    f[[k+str(l) for k in ['drift','dn','absdn','norm'] for l in L]]=out
    return f,events
if __name__=='__main__':
    cache=O/'parts';cache.mkdir(exist_ok=True)
    stats=[]
    for i,r in enumerate(I.sort_values(['src','key']).itertuples(),1):
        path=cache/(r.key+'.csv.gz')
        if path.exists() and '--resume' in sys.argv:
            f=pd.read_csv(path);events=f.n.nunique()
        else:
            f,events=scan(r)
            temp=path.with_suffix('.tmp')
            f.to_csv(temp,index=False,compression={'method':'gzip','compresslevel':1},float_format='%.10g')
            temp.replace(path)
        stats.append(dict(key=r.key,captures=events,slots=len(f),repeat=f.lag.gt(0).sum(),adjacent=f.lag.eq(1).sum(),
            leader_repeat=(f.lag.gt(0)&f['rank'].eq(0)&f.deferred.eq(1)).sum(),part_sha=sha(path.read_bytes())))
        if i%25==0 or i in [1,52,53,len(I)]:print(i,r.src,'repeat',sum(v['repeat'] for v in stats),'leaders',sum(v['leader_repeat'] for v in stats),flush=True)
    I.merge(pd.DataFrame(stats),on='key',validate='1:1').to_csv(O/'inventory.csv',index=False)
    print('Verified',len(I),I.bytes.sum())

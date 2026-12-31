"""Build prefix evidence for all local complete or partial trajectories."""
from pathlib import Path
import sys,hashlib,orjson as js,gzip,csv,os,time
import pandas as pd
from collections import Counter
R=Path('out'); O=R/'h180_offline';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
iv=pd.read_csv(v.D/'inventory.csv').set_index('key')
assert iv.ready.all() and iv.valid.all()
targets={}
for src in ['H35','H115','H82','H104','H64','H84']:
    a=pd.read_csv(R/'h172_offline'/(src+'.csv.gz'),usecols=['key','n','fingerprint'])
    for k,g in a.groupby('key'):targets[k]=dict(zip(g.n,g.fingerprint))
assert sum(map(len,targets.values()))==720880
cols='key n q b tq tb qb bb qconf bfconf qgap bgap block step masks strict'.split()
resume='--resume' in sys.argv
prev=pd.read_csv(O/'paths.csv') if resume else pd.DataFrame(columns=['key','steps'])
seen=set(prev.key);start=time.time()
for k in seen:targets.pop(k,None)
mode='a' if resume else 'w'
def stream():
    yield from v.rawstream(set(iv.index)-seen-set(iv[iv.src.isin(['Rank','Native','H31'])].index))
    if Path(__file__).with_name('legacy.py').exists():
        from legacy import more
        yield from more(iv,seen)
with (O/'choice.bin').open(mode+'b') as ch,(O/'history.bin').open(mode+'b') as fp,(O/'paths.csv').open(mode,newline='') as fout,gzip.open(O/'actions.csv.gz',mode+'t',newline='',compresslevel=1) as f:
    assert fp.tell()==prev.steps.sum()*32 and ch.tell()==prev.steps.sum()*4
    writer=csv.writer(f);meta=csv.writer(fout)
    if not resume:
        writer.writerow(cols);meta.writerow('key offset last edits steps root'.split())
    for k,raw in stream():
        r=iv.loc[k]
        assert v.sha(raw)==r.sha and k not in seen
        seen.add(k)
        wanted=targets.pop(k,{})
        ev={e['n']:e for e in v.lines(v.checked('traces/'+k[4:]+'.jsonl.gz'))} if wanted and r.src=='H115' else {}
        offset=fp.tell()//32;last=edits=0
        root=js.dumps([r.platform,r.uid,r['mode'],r.ids_sha])
        hist=hashlib.sha256(root);original=hashlib.sha256()
        for n,a in enumerate(v.lines(raw),1):
            b,s,q,c,h,t,p,w,bt,bp=v.unpack(a)
            original.update(js.dumps([b,s,q,c,h,t,p,w]))
            hist.update(js.dumps([b,s,h,t,p,q]))
            # Hash through the state including the K4 witness but excluding the decision.
            fp.write(hist.digest())
            native=set(q)==set(c) and all(t[h.index(j)]==val for j,val in zip(c,w))
            code=(c[0]+32*w[0]+1) if len(c)==1 else 0
            ch.write((code if native else -code-1).to_bytes(4,'little',signed=True))
            if not native:last=n;edits+=1
            hist.update(js.dumps(sorted(zip(c,w))))
            # One entry per step, including parallel steps. Only single decisions requested.
            if n not in wanted:continue
            if ev:
                e=ev[n];bt=e['bf_tokens'];bp=e['bf_probs']
            assert v.sha(js.dumps([t,p,bt,bp]))==wanted.pop(n)
            i=h.index(q[0]);j=min(range(len(h)),key=lambda l:(-bp[l],l!=i,h[l]))
            assert len(q)==1 and p[i]==max(p)
            writer.writerow([k,n,h[i],h[j],t[i],t[j],bt[i],bt[j],p[i],bp[j],p[i]-sorted(p)[-2],bp[j]-sorted(bp)[-2],b,s,len(h),int(t==bt)])
        assert n==r.steps and not wanted and edits==r.edits and original.hexdigest()==r.path,k
        meta.writerow([k,offset,last,edits,n,v.sha(root)])
        if len(seen)%200==0:print(len(seen),k,round(time.time()-start),flush=True)
assert not targets
print('missing',len(iv)-len(seen))
print('scan OK',len(seen))

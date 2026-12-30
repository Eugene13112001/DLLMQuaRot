"""H126. Emit compact BF16 scratch files for selected slots. Keep every original component."""
from pathlib import Path
import os,hashlib,gzip,zipfile,shutil,sys,json
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import pandas as pd,numpy as np,orjson as js
from concurrent.futures import ThreadPoolExecutor
O=Path(__file__).resolve().parent
R=next(p for p in O.parents if (p/'out/h125_offline').exists())/'out'
P=Path.home()/'Downloads'
H=next(P.glob('dream_h64_pilot*'))
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
D=R/'h125_offline';C=O/'scratch'
def sha(b):return hashlib.sha256(b).hexdigest()
manifest={s[66:]:s[:64] for s in (D/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
def read(k):
    assert sha((D/k).read_bytes())==manifest[k]
    return pd.read_csv(D/k,low_memory=False)
def raw(r):
    if r.src=='H64':
        return (H/r.key/'trace.jsonl.gz').read_bytes(),(H/r.key/'hidden.bf16').read_bytes()
    with zipfile.ZipFile(Z) as z:
        def get(f):return z.read(U+r.key+'/'+f)
        return get('trace.jsonl.gz'),get('hidden.bf16')
def job(r):
    trace,buf=raw(r)
    assert sha(trace)==r.sha and sha(buf)==r.hidden_sha and len(buf)==r.bytes
    if not len(buf):return dict(key=r.key,selected=0,vectors=0)
    arr=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
    requests=ask.get(r.key,{})
    meta={};off=0
    for n,line in enumerate(gzip.decompress(trace).splitlines(),1):
        a=js.loads(line)
        cap=a.get('capture')
        if not cap and a.get('h64_index') is None:continue
        pos=cap['positions'] if cap else list(range(32))
        assert off*8192==(cap['offset'] if cap else a['h64_index']*32*32768)
        if n in requests:
            for x in requests[n]:
                if x not in pos or x not in a['hidden']:continue
                i=a['hidden'].index(x)
                meta[n,x]=(off+pos.index(x),len(pos),a['tokens'][i],a['probs'][i],a['block'])
        off+=len(pos)*4
    assert off==len(arr)
    def grab(n,x):
        j,s,t,p,b=meta[n,x]
        return arr[j+s*np.arange(4)],t,p,b
    info=dict(key=r.key,vectors=0,selected=0)
    for name in ['leader','runner','answer']:
        g=batches[name].get(r.key)
        if g is None:continue
        for row in g.itertuples():
            try:
                v,t,p,b=grab(row.n,row.pos)
            except KeyError:
                assert False,(name,r.key,row.n,row.pos)
            assert t==row.token and abs(p-row.p)<1e-8 and row.block==b
            assert np.any(v,axis=1).all()
            caches[name][row.Index]=v
            info['vectors']+=4;info['selected']+=1
            if name=='leader' and row.lag>0:
                prev,tt,pp,bb=grab(row.prev_n,row.pos)
                assert bb==b and abs(pp-row.prevp)<1e-8 and row.prev_n+row.lag==row.n
                caches['prev'][int(row.previous)]=prev
                info['vectors']+=4
            if name=='answer':
                if (row.n,row.B) in meta:
                    w,tt,pp,bb=grab(row.n,row.B)
                    if tt==row.tb:
                        caches['alternative'][row.Index]=w
                        info['vectors']+=4
    return info
def main():
    global ask,batches,caches
    C.mkdir(exist_ok=True)
    inv=read('inventory.csv')
    assert set(inv.loc[inv.src.eq('H64'),'key'])=={j['job']['key'] for j in js.loads((H/'index.json').read_bytes())}
    with zipfile.ZipFile(Z) as z:assert set(inv.loc[inv.src.eq('H82'),'key'])=={n.split('/')[-2] for n in z.namelist() if n.startswith(U) and n.endswith('/hidden.bf16')}
    g=read('outcomes.csv.gz')
    p=pd.read_csv(R/'h107_offline/pairs.csv.gz',low_memory=False)
    k=['fid','left','right','ln','rn']
    g=g.merge(p[k+['tb']],on=k,validate='1:1')
    g=g[g.delta.notna()].sort_values(['primary','aligned','clean','id'],ascending=[False,False,False,True]).drop_duplicates('fid')
    g=g['id fid uid mode hkey hn A B ta tb delta goldA goldB delayedA flipA primary exact aligned clean single kind'.split()].copy()
    g.rename(columns=dict(hkey='key',hn='n',A='pos',ta='token'),inplace=True)
    g.n=g.n.astype(int)
    part=[]
    for r in inv.itertuples():
        if not r.slots:continue
        z=read('parts/'+r.key+'.csv.gz')
        part.append(z[z['rank'].isin([0,1])])
    full=pd.concat(part,ignore_index=True).merge(inv[['key','uid','src','mode','domain']],on='key',validate='m:1')
    assert len(full)==2*inv.captures.sum()
    lead=full[(full['rank']==0)&(full.deferred==1)].copy().reset_index(drop=True)
    run=full[(full['rank']==1)&(full.deferred==1)].copy().reset_index(drop=True)
    assert len(lead)==20634 and lead.revised.sum()==7099
    assert len(run[run.gate==1])==inv.runner_delayed.sum()
    lead['previous']=np.where(lead.lag>0,lead.lag.gt(0).cumsum()-1,-1)
    ids=['key','uid','mode','n','pos','token']
    a=g.merge(full[full['rank']==0].rename(columns={'kind':'gate_kind'}),on=ids,validate='m:1')
    missing=g[~g.key.isin(inv.key)]
    assert len(a)==516 and len(a)+len(missing)==len(g)==532
    missing.to_csv(O/'missing.csv',index=False)
    ask={};batches={}
    for name,tab in [('leader',lead),('runner',run),('answer',a)]:
        batches[name]=dict(tuple(tab.groupby('key')))
        for row in tab.itertuples():
            reg=ask.setdefault(row.key,{})
            reg.setdefault(row.n,set()).add(row.pos)
            if name=='leader' and row.lag>0:reg.setdefault(row.prev_n,set()).add(row.pos)
            if name=='answer':reg[row.n].add(row.B)
        print(name,len(tab),tab.uid.nunique(),flush=True)
    sizes=dict(leader=len(lead),runner=len(run),answer=len(a),alternative=len(a),prev=lead.lag.gt(0).sum())
    required=sum(sizes.values())*32768
    assert shutil.disk_usage(C).free+sum(p.stat().st_size for p in C.glob('*.bf16'))>required+700*1024**2
    caches={k:np.memmap(C/(k+'.bf16'),dtype='<u2',mode='w+',shape=(v,4,4096)) for k,v in sizes.items()}
    audits=[]
    with ThreadPoolExecutor(max_workers=3) as executor:
        for i,rec in enumerate(executor.map(job,inv.itertuples()),1):
            audits.append(rec)
            if i%50==0:print('Verified',i,flush=True)
    for buf in caches.values():buf.flush()
    a['has_B']=np.any(caches['alternative'],axis=(1,2))
    print('Both candidates',a.has_B.sum(),'primary',a.primary.sum(),'H125 eligible',a.aligned.sum())
    assert sum(z['selected'] for z in audits)==len(lead)+len(run)+len(a)
    for name,tab in [('leader',lead),('runner',run),('answer',a)]:tab.to_csv(O/(name+'.csv.gz'),index=False)
    inv.merge(pd.DataFrame(audits),on='key',validate='1:1').to_csv(O/'inventory.csv',index=False)
    (O/'cache.json').write_text(json.dumps({k:int(v) for k,v in sizes.items()},indent=2))
if __name__=='__main__':main()

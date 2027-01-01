"""H182. Reconstruct fixed-competitor finite contrasts and count independent replays."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import gzip, hashlib, zipfile, math
from pathlib import Path
import orjson as j
import pandas as pd
import numpy as np

O=Path('out/h182_offline')
W=Path('out/h180_offline')
H=Path('out/h181_offline')
DL=Path.home()/'Downloads'
def sha(b):
    return hashlib.sha256(b).hexdigest()
def load_lines(data):
    return [j.loads(s) for s in gzip.decompress(data).splitlines()]
def write(df,name):
    df.to_csv(O/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
def filehash(f):
    with f.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()
def plan():
    rows=[]
    def add(d,experiment,modes):
        names=['prompt','prefix','block']
        pilot=experiment=='180C'
        p,c,b=[d[k if pilot else k+'_ids'] for k in names]
        h=sha(j.dumps([p,c,b]))
        hidden=d['mask'] if pilot else [i for i,t in enumerate(b) if t==d['mask_id']]
        pre=len(p)//32*32
        start=len(p)+len(c)
        assert len(b)==32 and start%32==0 and len(hidden)>0
        if not pilot:
            assert d['position_start']==start and d['prefill']==pre
        if experiment in ('144','180AB'):
            assert h==d['input_sha']
        for m in modes:
            rows.append(dict(source=experiment,uid=d['uid'],mode=m,context=h,
              ref=d.get('job',d.get('id',d.get('pair',d.get('row')))),masks=len(hidden),
              start=start,pre=pre,prefix_calls=int(pre>0)+(start-pre)//32))
    with zipfile.ZipFile(DL/'h144_summary.zip') as z:
        for d in load_lines(z.read('input/replay64.jsonl.gz')):
            add(d,'144','QK')
    for d in j.loads(gzip.open('out/h168_diagnostics/jobs.json.gz','rb').read()):
        add(d,'168',d['mode'])
    with zipfile.ZipFile(DL/'h180_ab.zip') as z:
        jobs=load_lines(z.read('input/jobs.jsonl.gz'))
        for d in jobs:
            add(d,'180AB','QK')
    for d in load_lines((W/'pilot_replay.jsonl.gz').read_bytes()):
        add(d,'180C',d['mode'])
    a=pd.DataFrame(rows)
    write(a,'sources')
    assert a.groupby('context').masks.nunique().max()==1
    res=[]
    for group in ['144','168','180AB','union','180C','union+C']:
        x=a if group=='union+C' else a[a.source!='180C'] if group=='union' else a[a.source==group]
        y=x[x.masks>=2].drop_duplicates(['context','mode'])
        z=y.drop_duplicates('context')
        # Independent exact replay per state, without prefix sharing. Only cache-writing calls counted.
        res.append(dict(sample=group,records=len(x),contexts=x.context.nunique(),eligible=len(z),
          Q=sum(y['mode']=='Q'),K=sum(y['mode']=='K'),cache_rebuilds=len(y)+len(z),
          prefix_writes=int(y.prefix_calls.sum()+z.prefix_calls.sum()),
          kvq_probes=int(y.loc[y['mode']=='K','prefix_calls'].sum()),
          both_modes_probes=int(z.prefix_calls.sum()),
          bf_forward=len(z),bf_reverse=len(z),native_extra_forward=len(y),native_extra_reverse=len(y),
          both_modes_cache=3*len(z),both_modes_prefix_writes=int(3*z.prefix_calls.sum())))
    print(pd.DataFrame(res).to_string(index=False),flush=True)
    pd.DataFrame(res).to_csv(O/'budget.csv',index=False)
    return jobs
def extract(jobs):
    contexts=pd.read_csv(W/'AB_contexts.csv')
    jobs={int(r['job']):r for r in jobs}
    rows=[]
    with zipfile.ZipFile(DL/'h180_ab.zip') as z:
        for ix,u in contexts.iterrows():
            q=jobs[ix]
            path='results/%04d'%ix
            raw=z.read(path+'.json.gz')
            assert sha(raw)==j.loads(z.read(path+'.done'))['sha256']
            d=j.loads(gzip.decompress(raw))
            assert d['meta']['input_sha']==q['input_sha'] and d['status']=='PASS'
            assert (u.key,u.uid,u.source_sha,u.n,u['mode'])==(q['key'],q['uid'],q['source_sha'],q['n'],q['mode'])
            arms=d['rows']
            h=d['hidden']
            assert len(arms)==19 and h==q['hidden']
            bf=arms['BF_ZZ_ZZ']
            i=h.index(bf['fp32_pos'])
            t=max((r for r in range(len(h)) if r!=i),key=lambda r:bf['bf_tokens_p'][r])
            def contrast(a):
                p=a['bf_tokens_p']
                return math.log(p[i])-math.log(p[t])
            for m in 'QK':
                x=arms[m+'_XX_XX']
                for case,base,k,v,joint in [
                    ('A',bf,arms[m+'_XZ_XZ'],arms[m+'_ZX_ZX'],x),
                    ('B',x,arms[m+'_XX_YX'],arms[m+'_XX_XY'],arms[m+'_XX_YY'])]:
                    f,sk,sv,g=map(contrast,[base,k,v,joint])
                    dk,dv=sk-f,sv-f
                    rows.append(dict(job=ix,mode=m,case=case,uid=u.uid,state=q['input_sha'],tag=u.key[4:],
                      n=u.n,block=u.block,source_sha=u.source_sha,origin=u['mode'],i=h[i],j=h[t],
                      ti=bf['top2_ids'][i][0],tj=bf['top2_ids'][t][0],
                      reference_tie=int(bf['position_tie'] or bf['token_ties'][i] or bf['token_ties'][t]),
                      f=f,sk=sk,sv=sv,g=g,dk=dk,dv=dv,shift=g-f,interaction=g-sk-sv+f,
                      additive=f+dk+dv,adaptive_flip=int(joint['fp32_pos']!=bf['fp32_pos']),
                      native_flip=int(joint['native_pos']!=bf['native_pos']),
                      changed_tokens=int(any(joint['top2_ids'][l][0]!=bf['top2_ids'][l][0] for l in [i,t])),
                      third=int(joint['fp32_pos'] not in [h[i],h[t]])))
            if ix%400==0:print('verified',ix+1,flush=True)
    a=pd.DataFrame(rows)
    ref=pd.read_csv(H/'inputs180.csv.gz').query('case!="age"')
    a=a.merge(ref,on=['job','mode','case','state','uid','origin'],validate='1:1')
    assert len(a)==6696 and (a.adaptive_flip==a.observed%2).all() and (a.native_flip==a.native%2).all()
    assert np.allclose(a.query('case=="A"').f,a.query('case=="A"').P_base,atol=1e-6)
    write(a,'contrasts')
if __name__=='__main__':
    O.mkdir(parents=True,exist_ok=True)
    for name,digest in [('h180_ab','6a1d3101236983dae08055aad810cb9818d1586a09bdaff351f836602767e89c'),
                        ('h144_summary','65a0c0f37bf321c9ee31eff3f1010aaaaace6b95257adf63e048a0d6b1d507cc')]:
        assert filehash(DL/(name+'.zip'))==digest
    extract(plan())

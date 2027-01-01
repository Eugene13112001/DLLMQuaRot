"""Verify the frozen H180 run and extract small tables. No GPU is required."""
import csv, gzip, hashlib, json, math, sys, zipfile
from pathlib import Path
import orjson
import numpy as np
import pandas as pd

OUT = Path('out/h180_results')
EXPECTED = '6a1d3101236983dae08055aad810cb9818d1586a09bdaff351f836602767e89c'
PACKAGE = '650162bce0b05f1632b279cc319c0e2664117c9e43dc1313602b11b3f80e7b6a'
TYPES = dict(ZZ_ZZ='BF', XX_XX='native', XZ_XZ='K_only', ZX_ZX='V_only',
             XX_ZZ='old_only', ZZ_XX='recent_only', XX_YY='restore_both',
             ZZ_YY='history_only', XX_YX='restore_K', XX_XY='restore_V')
def sha(data):
    return hashlib.sha256(data).hexdigest()

def extract(job, context, payload, table, features, layers, geometry):
    doc=orjson.loads(gzip.decompress(payload))
    h=doc['hidden']
    meta=doc['meta']
    assert meta['job']==job and meta['input_sha']==context['input_sha']
    assert meta['uid']==context['uid'] and meta['mode']==context['origin']
    assert meta['status']==doc['status']=='PASS' and meta['package']==PACKAGE
    assert len(doc['checks'])==6 and all(doc['checks'].values())
    assert len(h)==context['masks'] and doc['prefix_length']==context['block']+context['prompt_n']
    rows=doc['rows']
    assert len(rows)==19 and doc['epsilon']==[.01,.03,.1,.3,1.,'measured']
    assert sum(r['measured_violation'] for r in rows.values())==meta['violations']
    b=rows['BF_ZZ_ZZ']
    i=h.index(b['native_pos'])
    f=h.index(b['fp32_pos'])
    ref=np.array(b['top2_p'])[:,0]
    assert b['native_tp']==b['fp32_tp']==0
    base={k:context[k] for k in ('uid','origin','depth','domain','fold','pilot','masks','block')}
    base.update(job=job,old_prompt=doc['old_prompt'],recent_prompt=doc['recent_prompt'])
    for mode in ('Q','K'):
        # Error norms for each segment and component. Layer squared norms add.
        kv=np.array(doc['kv'][mode],dtype=float)
        assert kv.shape==(36,2,2,5) and np.isfinite(kv).all()
        u,v,w,dot,refnorm=kv.transpose(3,0,1,2)
        assert np.allclose(u*u+v*v+2*dot,w*w,rtol=3e-4,atol=2e-5)
        fr=dict(**base,mode=mode)
        for group,sub in [('all',kv),('old',kv[:,:1]),('recent',kv[:,1:])]:
            for typ,q in zip(('K','V'),(sub[:,:,0,:],sub[:,:,1,:])):
                a,c,d,z=np.sqrt(np.square(q[:,:,[0,1,2,4]]).sum((0,1)))
                for name,val in zip(('round','history','total'),(a,c,d)):
                    fr[f'{group}_{typ}_{name}']=val/max(z,1e-20)
                fr[f'{group}_{typ}_cos']=q[:,:,3].sum()/max(a*c,1e-20)
        features.append(fr)
        geometry.append(kv.astype(np.float32))
    for label,r in rows.items():
        mode,arm=label.split('_',1)
        p=np.array(r['native_probs'])
        j=h.index(r['native_pos'])
        assert p.argmax()==j
        native=2*int(r['native_tokens'][i]!=b['native_tokens'][i])+int(i!=j)
        assert native==r['native_tp']
        fp=2*int(r['top2_ids'][f][0]!=b['top2_ids'][f][0])+int(b['fp32_pos']!=r['fp32_pos'])
        assert fp==r['fp32_tp']
        a,alt,competitor=r['log_ABC']
        logp=np.log(np.array(r['top2_p'])[:,0])
        dl=logp-np.log(ref)
        srt=np.sort(p)
        key=dict(**base,mode=mode,arm=TYPES[arm])
        key.update(native=native,T=native//2,P=native%2,any=int(native>0),
                   fp=fp,fp_T=fp//2,fp_P=fp%2,fp_any=int(fp>0),
                   tie=int(r['native_position_tie']),fp_tie=int(r['position_tie'] or r['token_ties'][f]),
                   above=int(bool(r['above_09'])),maxp=srt[-1],g=math.log(srt[-1]/srt[-2]),
                   token_margin=a-alt,pos_margin=max(a,alt)-competitor,
                   orig_gap=a-competitor,compensated=int(fp==2 and a<competitor-1e-6 and alt>competitor+1e-6),
                   conf_shift=dl.mean(),conf_spread=dl.std(),span_i=r['span'][f],
                   native_bf_index=h[i],native_index=h[j],native_bf_token=b['native_tokens'][i],
                   token_at_bf=r['native_tokens'][i],native_token=r['native_tokens'][j])
        for rad,cap in zip(('01','03','10','30','100','actual'),r['bounds']):
            slack=cap['slack_01_10_11']
            for tp,x in enumerate(slack,1):
                key[f'slack_{rad}_{tp}']=x
        key['violation']=int(r['measured_violation'])
        key['feasible_count']=1+sum(x>=-1e-5 for x in slack)
        key['boundary']=int(fp!=0 and abs(slack[fp-1])<=1e-5)
        assert key['violation']==int(fp!=0 and slack[fp-1]<-1e-5)
        table.append(key)
        # Relative RMS at each layer for attention and residual outputs.
        diff=np.array(r['layer_delta'])
        assert diff.shape==(36,2,len(h))
        den=np.linalg.norm(np.array(b['layer_norm']),axis=-1)
        layers.append((np.linalg.norm(diff,axis=-1)/np.maximum(den,1e-20)).astype(np.float32))

def inputs(z):
    ctx=list(csv.DictReader(z.read('input/AB_contexts.csv').decode().splitlines()))
    assert len(ctx)==1674 and len(set((a['uid'],a['depth']) for a in ctx))==1674
    meta={a['job']:a for a in csv.DictReader(z.read('per_id.csv').decode().splitlines())}
    assert len(meta)==len(set(a['input_sha'] for a in meta.values()))==1674
    for i,c in enumerate(ctx):
        m=meta[f'{i:04d}']
        assert all(m[k]==c[k] for k in ['uid','mode','depth','fold','pilot'])
        assert m['status']=='PASS' and m['package']==PACKAGE
        assert int(m['fold'])==int(sha(('172:'+c['uid']).encode())[:10],16)%5
        for k in ['depth','block','fold','masks','prompt_n']:
            c[k]=int(c[k])
        c['origin']=c.pop('mode')
        c['input_sha']=m['input_sha']
        c['pilot']=int(m['pilot']=='True')
    return ctx,meta

def main(file):
    if not __debug__:
        raise RuntimeError('Run without -O so all integrity checks are enabled.')
    with file.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    print('SHA-256',digest,flush=True)
    assert digest==EXPECTED, 'Unexpected archive SHA-256'
    table,features,layers,geometry=[],[],[],[]
    with zipfile.ZipFile(file) as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        assert z.read('COLLECTED').strip()==b'1674'
        assert sum(name.endswith('.done') for name in names)==1674
        assert sum(name.startswith('results/') and name.endswith('.json.gz') for name in names)==1674
        for name in names:
            if not name.startswith('results/'):z.read(name)
        ctx,meta=inputs(z)
        assert orjson.loads(z.read('PILOT'))=={'Q':19,'K':21}
        for job,m in sorted(meta.items()):
            prefix='results/'+job
            done=orjson.loads(z.read(prefix+'.done'))
            raw=z.read(prefix+'.json.gz')
            assert done['job']==job and done['input_sha']==m['input_sha']
            assert done['sha256']==m['sha256']==sha(raw)
            extract(job,ctx[int(job)],raw,table,features,layers,geometry)
            if (int(job)+1)%250==0:print('verified',int(job)+1,flush=True)
    df=pd.DataFrame(table)
    feats=pd.DataFrame(features)
    assert len(df)==31806 and not df.duplicated(['job','mode','arm']).any()
    assert df.uid.nunique()==787 and df.groupby('uid').fold.nunique().max()==1
    assert not df.isna().any().any() and np.isfinite(feats.select_dtypes('number')).all().all()
    OUT.mkdir(exist_ok=True,parents=True)
    df.to_csv(OUT/'decisions.csv.gz',index=False)
    feats.to_csv(OUT/'kv_features.csv.gz',index=False)
    np.savez_compressed(OUT/'layers.npz',delta=np.stack(layers),kv=np.stack(geometry))
    (OUT/'source.json').write_text(json.dumps(dict(sha256=digest,contexts=len(ctx),tasks=df.uid.nunique(),
        evaluations=len(df),review=0,violations=int(df.violation.sum()),package=PACKAGE),indent=2))
    print(df.groupby(['mode','arm']).agg({'T':'sum','P':'sum','any':'sum','tie':'sum','violation':'sum'}))

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/h180_ab.zip')

"""Prepare paired directional contrasts using verified raw and cached H180 data."""
from pathlib import Path
import os,hashlib,zipfile,orjson,gzip
import pandas as pd
import numpy as np
O=Path('out/h181_offline')
D=Path.home()/'Downloads'
H=Path('out/h173_offline')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(d,k):
    pd.DataFrame(d).to_csv(O/(k+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
def read173(k):
    f=H/(k+'.csv.gz')
    assert sha(f)+'  '+f.name in (H/'SHA256.txt').read_text().splitlines()
    return pd.read_csv(f)

def prepare():
    O.mkdir(parents=True,exist_ok=True)
    file=D/'h180_ab.zip'
    assert sha(file)=='6a1d3101236983dae08055aad810cb9818d1586a09bdaff351f836602767e89c'
    rows=[]
    with zipfile.ZipFile(file) as z:
        for idx in range(1674):
            path=f'results/{idx:04d}'
            payload=z.read(path+'.json.gz')
            assert hashlib.sha256(payload).hexdigest()==orjson.loads(z.read(path+'.done'))['sha256']
            d=orjson.loads(gzip.decompress(payload))
            u=d['meta']
            assert int(u['job'])==idx and d['status']=='PASS' and all(d['checks'].values())
            r=d['rows']
            assert len(r)==19
            bf=r['BF_ZZ_ZZ']
            i=d['hidden'].index(bf['fp32_pos'])
            others=[j for j in range(len(d['hidden'])) if j!=i]
            j=max(others,key=lambda a:bf['top2_p'][a][0])
            def margins(key):
                arm=r[key]
                pos=np.log(np.array(arm['top2_p'])[:,0])
                a,b,c=arm['log_ABC']
                assert abs(max(a,b)-pos[i])<2e-5 and abs(c-max(pos[others]))<2e-5
                return dict(P=max(a,b)-c,T=a-b,R=pos[i]-pos[j],Y=a-c),pos
            for m in 'QK':
                x=m+'_XX_XX'
                root=dict(uid=u['uid'],state=u['input_sha'],mode=m,job=idx,fold=u['fold'],depth=u['depth'],
                          origin=u['mode'],domain=u['uid'].split('/')[0],pilot=int(u['pilot']),masks=len(d['hidden']))
                norms=np.array(d['kv'][m])
                for l,ch in enumerate('KV'):
                    for age,q in [('old',norms[:,0,l]),('recent',norms[:,1,l])]:
                        a,b,w,c=np.sqrt(np.square(q[:,[0,1,2,4]]).sum(0))
                        root[ch+age+'_r']=a/c
                        root[ch+age+'_h']=b/c
                        root[ch+age+'_cos']=q[:,3].sum()/max(a*b,1e-20)
                for case,base,k,v,y in [('A','BF_ZZ_ZZ',m+'_XZ_XZ',m+'_ZX_ZX',x),
                        ('B',x,m+'_XX_YX',m+'_XX_XY',m+'_XX_YY'),
                        ('age','BF_ZZ_ZZ',m+'_XX_ZZ',m+'_ZZ_XX',x)]:
                    a,b,c,g=[margins(s) for s in (base,k,v,y)]
                    zhat=b[1]+c[1]-a[1]
                    t=g[0]
                    exact=r[y]
                    row=dict(root,case=case,vector=zhat[i]-max(zhat[others]),vector_pick=int(zhat.argmax()),
                             bf_leader=i,leader=d['hidden'].index(exact['fp32_pos']),native=exact['native_tp'],
                             observed=exact['fp32_tp'],base_code=r[base]['fp32_tp'],base_native=r[base]['native_tp'],
                             tie=int(any(r[g0]['position_tie'] or r[g0]['token_ties'][i] for g0 in [base,k,v,y])))
                    for metric in t:
                        for role,obj in zip(['base','k','v','target'],[a,b,c,g]):
                            row[metric+'_'+role]=obj[0][metric]
                    assert row['tie'] or (2*(t['T']<0)+int(t['P']<0))==row['observed']
                    rows.append(row)
            if idx%400==0:print('verified',idx+1)
    frame=pd.DataFrame(rows)
    assert len(frame)==10044 and frame.state.nunique()==1674 and frame.uid.nunique()==787
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    save(frame,'inputs180')
if __name__=='__main__':prepare()

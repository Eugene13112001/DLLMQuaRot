"""Count unique stored replay locations. Check alignment and reproduce the headline."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,zipfile
O=Path('out/h177_future');base=O.parent/'h176_after'
read=lambda f:pd.read_csv(f,dtype={'key':str},low_memory=False)
d=read(base/'pairs.csv.gz');z=read(O/'windows.csv.gz')
e=read(base/'events.csv.gz')
a=z[z.unit.eq('H176')&z.H.eq(8)].copy()
e=e[e.gate.eq(1)&e.known.eq(0)]
rows=[]
for side in 'AB':
    x=a[['key','primary','delta','uid','mode','source','design','bl',side+'key',side+'_sha']].rename(columns={'key':'pair',side+'key':'key',side+'_sha':'sha'})
    y=x.merge(e[['key','block','step','n']],on='key')
    y=y[(y.block>y.bl)&(y.block<=y.bl+256)].copy()
    y['side']=side
    rows.append(y)
p=pd.concat(rows)
assert len(p)==(a.Agate+a.Bgate-a.Aknown-a.Bknown).sum()
p['changed']=p.primary&p.delta.abs().eq(1)
p['priority']=np.where(p.changed,1,np.where(p.primary,2,3))
p.sort_values(['priority','uid','key','n']).to_csv(O/'missing_links.csv',index=False)
u=p.sort_values(['priority','uid','key','n']).drop_duplicates(['sha','n'])
u.to_csv(O/'replay_locations.csv',index=False)
print('replay',u.groupby('priority').agg({'n':'size','sha':'nunique','uid':'nunique'}))
m=read(O/'margins.csv.gz')
c=read(O/'inventory.csv')
assert len(c)==1465 and m.margin.isna().all()
f=pd.read_csv(O.parent/'h123a_analysis/arms.csv')
assert f.same_tokens_H94.all() and len(f)==148
with zipfile.ZipFile(Path.home()/'Downloads/h123a.zip') as ar:
    import io
    ar_info=pd.read_csv(ar.open('per_id.csv')).set_index(['fid','arm'])
    for row in z[z.unit.eq('H123A')&z.H.eq(8)].itertuples():
        for side in 'AB':
            rr=ar_info.loc[(row.fid,getattr(row,'arm'+side))]
            assert rr.length>=row.bl+32*9
            assert getattr(row,side+'margin_key')=='123a:'+row.fid+'_'+getattr(row,'arm'+side)
inv=read(base/'traces.csv.gz')
assert set(c.key)|set(read(O/'missing.csv').missing_raw_key)==set(inv.key)|set(c[c.tag.str.startswith('123a:')].key)
assert z[z.unit.eq('H123A')].dunion.isna().all()
b=z[z.primary&z.unit.eq('H176')&z.delta.abs().eq(1)]
assert len(b[b.H.eq(8)&b.fit])==105
k=z[z.fit]
for s in 'AB':
    assert (k[s+'union']<=k[s+'gate']).all()
    assert (k[s+'union']>=k[s+'P']).all() and (k[s+'union']>=k[s+'T']).all()
    assert (k[s+'union']==k[s+'P']+k[s+'T']-k[s+'joint']).all()
x=read(O/'tests.csv')
assert (x.holm>=x.p-1e-10).all()
for r in x[(x.scope=='main')&(x.hypothesis=='contrast')].itertuples():
    v=b[b.H.eq(r.H)].groupby(['uid','outcome'])[r.metric].mean().unstack()
    assert np.isclose(v.gain.mean()-v.loss.mean(),r.estimate)
# Save all local diagnostics, without treating single-state tests as branch outcomes.
h168=read(O.parent/'h168_diagnostics/states.csv')
assert len(h168)==88
h168.to_csv(O/'H168_context.csv',index=False)
files=[base/f for f in ['pairs.csv.gz','windows.csv.gz','events.csv.gz','traces.csv.gz']]
files.extend(O.parent/f for f in ['h166_offline/shared.csv','h166_offline/all.csv.gz','h168_diagnostics/states.csv','h123a_analysis/arms.csv','h123a_analysis/forks.csv','h144_offline/inventory.py','h104_offline/reader.py'])
(O/'inputs.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
print('OK',len(z),len(x),len(u),len(m))

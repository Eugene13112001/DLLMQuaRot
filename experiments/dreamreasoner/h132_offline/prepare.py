"""Assemble the logged top-two decisions, H130 controls and frozen H112 axes."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
files={}
def checked(i,name):
    base=D.parent/f'h{i}_offline'
    man={s[66:]:s[:64] for s in (base/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    f=base/name
    assert sha(f.read_bytes())==man[name],name
    files[f'H{i}/'+name]=man[name]
    return f
def rd(i,n):return pd.read_csv(checked(i,n),low_memory=False)
def save(t,name):t.to_csv(D/name,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if str(name).endswith('.gz') else None)
old=rd(130,'dataset.csv.gz').query('top2').copy()
old['origin']='H130'
x=rd(131,'recovered.csv')
rs=rd(131,'recovered_states.csv')
assert np.array_equal(rs.row,x.index) and (rs.state==x.state).all()
extra=x.rename(columns={'block':'bl'}).copy()
extra['origin']='H131'
for a,b in zip(['a_p0','b_p0','a0','b0','masks'],['pA','pB','tokenA','tokenB','masks']):extra[a]=rs[b]
cols='origin state uid key n mode kind bound bl step masks A B a0 b0 a_p0 b_p0'.split()
t=pd.concat([old[cols],extra[cols]],ignore_index=True)
t['seen_task']=t.uid.isin(old.uid)
t['row']=t.index
t['fold']=t.uid.map(lambda s:int(sha(('H125-1|'+s).encode()),16)%5)
assert t.state.is_unique and len(t)==745 and len(old)==476 and (t.bound!=0).sum()==564
assert (old.fold.values==t.fold[:len(old)].values).all()
v0=np.load(checked(130,'pairs_bf16.npy'),allow_pickle=False)[old.slot.to_numpy(int)]
v1=np.load(checked(131,'recovered_bf16.npy'),allow_pickle=False)
assert all(sha(v.tobytes())==h for v,h in zip(v1,rs.sha))
v=np.concatenate([v0,v1])
assert v.dtype==np.uint16 and v.shape==(745,2,4,4096)
np.save(D/'pairs.npy',v,allow_pickle=False)
t['sha']=[sha(a.tobytes()) for a in v]
# Verify the pre-choice metadata against the independently collected H112 inventory.
meta=rd(112,'meta.csv.gz')
link=t.merge(meta[meta.src=='H82'][['key','n','qa','qb','block','p','p2','step','masks','mode','uid']],on=['key','n','step','masks','mode','uid'],validate='1:1')
assert len(link)==len(t) and (link.A==link.qa).all() and (link.B==link.qb).all() and (link.bl==link.block).all()
assert np.allclose(link.a_p0,link.p) and np.allclose(link.b_p0,link.p2)
save(t,'pairs.csv')
z=dict(np.load(checked(130,'top2.npz'),allow_pickle=False))
ctrl=z['scores'][0,-1][:,old.row.values]
assert z['models'].tolist()==['A','C','G'] and z['levels'][-1]=='full'
np.save(D/'h130_scores.npy',ctrl)
labels=rd(112,'splits.csv.gz')
base=labels.query("src=='H64' and gate==1 and split=='train'").copy()
assert set(base.uid).isdisjoint(t.uid)
save(base,'axis_training.csv.gz')
for mode in ['Q','K','both']:
    w=[];idx=base.row if mode=='both' else base.loc[base['mode']==mode,'row']
    for l in [8,17,26,35]:
        a=np.load(checked(112,f'models/A{l}_{mode}.npz'),allow_pickle=False)
        assert np.array_equal(a['train'],idx) and list(a['outputs'][-2:])==['token','order']
        assert np.isfinite(a['beta']).all() and float(a['relative_residual'])<.002
        w.append(a['beta'][:,[5,4]].astype(float))
    w=np.stack(w)
    importance=((w/np.linalg.norm(w,axis=1,keepdims=True))**2).sum(2)
    top=np.argsort(-importance,axis=1,kind='stable')[:,:32]
    np.savez_compressed(D/f'axes_{mode}.npz',w=w,top=top,train=idx.to_numpy(),layers=[8,17,26,35])
    print('H64 axes',mode,len(idx),base[base.row.isin(idx)].uid.nunique())
print(t.groupby(['origin','seen_task','mode','kind']).bound.agg(['size',lambda x:(x!=0).sum()]))
print('tasks',t.uid.nunique(),t[t.bound!=0].uid.nunique())
(D/'sources.json').write_text(json.dumps(files,indent=2))

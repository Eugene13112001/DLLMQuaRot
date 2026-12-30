from pathlib import Path
import pandas as pd,numpy as np,os,sys,hashlib,json,itertools
os.chdir(Path(__file__).parent)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
archive='--archive' in sys.argv
if archive:
 for item in Path('SHA256.txt').read_text().splitlines():
    digest,file=item.split('  ',1)
    assert sha(file)==digest,file
B=Path('../h150_offline') if not archive else Path('inputs')
l=pd.read_csv('located.csv')
a=pd.read_csv('cohort.csv')
u=pd.read_csv('cases.csv')
assert len(a)==705 and a.uid.nunique()==546 and a.loss.sum()==115 and a.bf.eq(1).all()
assert not a.duplicated(['uid','quant']).any()
assert len(l)==79 and l.reason.notna().sum()==44 and l.stage.eq('reason').sum()==24
g=pd.read_csv(B/'checks.csv.gz');g=g[g.tag.isin(a.tag)]
assert len(g)==a.gates.sum()==36994
g={k:s for k,s in g.groupby('tag')}
empty=pd.DataFrame(columns=['block','label'])
for r in l.itertuples():
 e=g.get(r.tag,empty)
 for prefix,lower,upper in [('prior',-9999,r.block),('last8',r.block-256,r.block),('here',r.block,r.block+32)]:
    w=e[e.block.between(lower,upper-1)]
    assert len(w)==getattr(r,prefix+'_n')
    assert w.label.isin([1,3]).sum()==getattr(r,prefix+'_v')
p=pd.read_csv('pairs.csv').merge(l[['tag','uid','stage']])
assert not p.duplicated(['group','control']).any()
assert all(p.bf_lost/p.bf_kept<=2) and all(p.bf_lost/p.bf_kept>=.5)
alltags=a.set_index('tag')
results=[]
for scope,w in [('main',p[p.stage=='reason']),('no_math',p[(p.stage=='reason')&(p.bench!='math')])]:
 for part in ['prior','last8']:
    ratios=[]
    for r in w.itertuples():
        row=[]
        for k,b in [(r.tag,r.block_lost),(r.control,r.block_kept)]:
            s=g.get(k,empty);s=s[s.block<b]
            if part=='last8':s=s[s.block>=b-256]
            row.append(s.label.isin([1,3]).mean())
        if np.isfinite(row).all():ratios.append([r.uid,alltags.at[r.control,'uid'],*row])
    t=pd.DataFrame(ratios,columns=['uid','ctrl','x','y'])
    from scipy.sparse.csgraph import connected_components
    m=np.asarray([[bool({a,b}&{c,d}) for a,b in zip(t.uid,t.ctrl)] for c,d in zip(t.uid,t.ctrl)],dtype=int)
    _,ids=connected_components(m,directed=False)
    delta=(t.x-t.y).groupby(ids).sum().to_numpy()
    signs=np.array(list(itertools.product([-1,1],repeat=len(delta))),dtype=np.int8)
    pv=(np.abs(signs@delta)>=abs(delta.sum())-1e-10).mean()
    results.append(dict(scope=scope,part=part,n=len(t),lost=t.x.mean()*100,retained=t.y.mean()*100,p=pv))
    if scope=='main':
        v=pd.read_csv('joint_pairs.csv')
        r=v[(v.stage=='reason')&(v.metric=='v')&(v.window==(8 if part=='last8' else 0))].iloc[0]
        np.testing.assert_allclose([r['diff'],r.p],[100*(t.x-t.y).mean(),pv])
print(results)
e=pd.read_csv('at_token.csv')
assert not e.q_chosen.any() and not e.bf_chosen.any()
d=pd.read_csv('digit_blocks.csv.gz')
assert d.tokens.sum()==a.length.sum() and d.flips80.sum()==910
s=pd.read_csv('sums.csv');assert len(s[(s.uid=='aime/2050')&s.first_instance&(s.pivot_step<s.lhs_last)&(s.stated==188)])==2
for f in ['joint_pairs','extra','phase','matched']:
 z=pd.read_csv(f+'.csv')
 for _,j in z.groupby('family' if 'family' in z else np.zeros(len(z))):
    j=j.sort_values('p')
    np.testing.assert_allclose(np.maximum.accumulate(j.p.to_numpy()*np.arange(len(j),0,-1)).clip(0,1),j.holm,atol=1e-8)
if not archive:pd.DataFrame(results).to_csv('validation.csv',index=False)
print('Verified',len(a),len(l),len(e))

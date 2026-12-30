"""Read back the packaged snapshot and independently check the main counts, tests and raw vector arithmetic."""
from common import *
d=pd.read_csv(D/'events.csv');x=np.load(D/'pre.npy',allow_pickle=False)
assert len(d)==745 and d.uid.nunique()==259 and d.state.is_unique
assert np.array_equal(d.row,np.arange(745))
def vec(a):return (np.frombuffer(a.tobytes(),dtype='<u2').astype('uint32')<<16).view('f').astype(float)
def sim(a,b):
    v,w=vec(a),vec(b)
    return (v@w)/(np.linalg.norm(v)*np.linalg.norm(w))
def in_common(u,v):
    return any(u[j:j+32]==v[i:i+32] for j in range(97) for i in range(97))
for r,s in zip(d.itertuples(),map(js.loads,gzip.open(D/'snapshot.jsonl.gz')),strict=True):
    assert s['state']==r.state and sha(x[r.row].tobytes())==r.sha
    for j,l in enumerate(layers):assert abs(sim(x[r.row,0,j],x[r.row,1,j])-getattr(r,f'cos{l}'))<1.e-10
    a,b=s['L'][1],s['R'][1]
    aa,bb=dict(zip(a[0],a[1])),dict(zip(b[0],b[1]))
    assert r.a_changed==(bb[r.A]!=r.a0) and r.b_changed==(aa[r.B]!=r.b0)
    assert r.shock_n==sum(aa[k]!=bb[k] for k in aa.keys()&bb.keys())
    off=min(r.bl,32)
    assert r.third_n==sum(s['x'][off+k]!=s['y'][off+k] for k in aa.keys()&bb.keys())
    if not pd.isna(r.persist128):
        assert r.persist128==int(not in_common(s['x'][off+32:],s['y'][off+32:]))
    if pd.notna(r.delta):assert r.complete and r.delta==s['goldB']-s['goldA']
assert len(pd.read_csv(D/'other_positions.csv.gz'))==d.other.sum()==11237
assert (d.persist128.count(),d.delta.count(),int(d.fixed.sum()),int(d.spoiled.sum()))==(744,561,68,65)
assert d.response.value_counts().to_dict()=={'both':181,'neither':502,'a':34,'b':28}
m=pd.read_csv(D/'motion.csv.gz');v=np.load(D/'motion.npy')
assert len(m)==len(v)==130 and m.row.nunique()==19
for t in m.itertuples():
    for j,l in enumerate(layers):assert abs(1-sim(v[t.slot,0,j],v[t.slot,1,j])-getattr(t,f'drift{l}'))<1.e-10
p=pd.read_csv(D/'primary.csv');b=np.load(D/'bootstrap.npz');assert len(p)==36
assert (b['weights'].sum(1)==259).all()
arr=b['diffs']
for r in p.dropna(subset=['p']).itertuples():
    a=arr[int(r.slot)];a=a[np.isfinite(a)]
    assert np.allclose(np.percentile(a,[2.5,97.5]),[r.lo,r.hi])
    assert abs(r.p-(1+sum(abs(a-r.diff)>=abs(r.diff)-2.e-12))/(1+len(a)))<1.e-7
q=p.p.fillna(1).sort_values()
for i,k in enumerate(q.index):
    if pd.notna(p.at[k,'p']):assert np.isclose(p.at[k,'holm36'],min(1,max((36-j)*q.iloc[j] for j in range(i+1))))
for kind in ['All','Pure','Mixed']:
    t=d if kind=='All' else d[d.kind==kind]
    s=p[p.kind==kind].set_index('test')
    for test,col in [('E','persist128'),('F1','flip'),('F2','delta'),('D1','shock_rate'),('D2','third_rate')]:
        u=t.groupby('response')[col].mean()
        assert np.isclose(u.both-u.neither,s.at[test,'diff'])
    assert np.isclose(s.at['C','diff'],t[t.adjacent==1].both.mean()-t[t.adjacent==0].both.mean())
    assert np.isclose(s.at['B','diff'],t[t.numeric_op==1].both.mean()-t[t.numeric_op==0].both.mean())
    for test,col in [('G','both')]+[('A'+str(l),'cos'+str(l)) for l in layers]:
        if test=='G':v1=t.groupby(['uid','kind','mode'])[col].mean().unstack().reindex(columns=['Q','K']).dropna()
        else:v1=t.groupby(['uid','mode','kind','adjacent','response'])[col].mean().unstack().reindex(columns=['both','neither']).dropna()
        v2=(v1.iloc[:,0]-v1.iloc[:,1]).groupby(level=0).mean()
        assert len(v2)==s.at[test,'n1'] and np.isclose(v2.mean(),s.at[test,'diff'],equal_nan=True)
assert len(pd.read_csv(D/'contexts.csv.gz'))==len(d)
info=dict(pairs=len(d),tasks=d.uid.nunique(),signed=int(d.known.sum()),grades=int(d.delta.count()),windows=int(d.persist128.count()),tests=len(p),
          estimable=int(p.p.count()),holm05=int((p.holm36<.05).sum()),post_capture_pairs=m.row.nunique(),positions=len(m),models=0)
(D/'validation.json').write_text(json.dumps(info,indent=2))
print(info)

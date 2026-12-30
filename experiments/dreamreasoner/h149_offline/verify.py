from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,json,scipy,platform
os.chdir(Path(__file__).parent)
if not __debug__:raise SystemExit('Assertions required')
verify='--archive' in sys.argv
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
if verify:
 for line in Path('SHA256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert sha(name)==digest,name
for name,h in json.loads(Path('inputs.json').read_text()).items():assert sha(name)==h
a=pd.read_csv('events.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
by={k:j.sort_values('n') for k,j in g.groupby('tag')}
assert a.tag.is_unique and len(a)==1412 and len(g)==171953
assert a.use.sum()==1106 and a.reason.eq('eligible').sum()==594
assert not a[a.use].duplicated(['uid','quant']).any()
f=pd.read_csv('after16.csv').set_index('tag')
steps={}
for r in a.itertuples():
 if r.gates==0:
    assert r.tag not in by and r.alarm==0
    continue
 v=by[r.tag];y=np.isin(v.label,[1,3]).astype(int)
 assert len(y)==r.gates
 if r.gates<32:
    assert pd.isna(r.i)
    continue
 roll=np.convolve(y,np.ones(16,dtype=int),mode='valid')
 jumps=roll[16:]-roll[:-16]
 assert max(jumps)==r.peak
 first=np.flatnonzero(jumps>=3)
 assert int(len(first)>0)==r.alarm
 if len(first):
    i=first[0]+32
    assert r.i==i and r.prev16==sum(y[i-32:i-16]) and r.cur16==sum(y[i-16:i])
    assert r.depth==v.block.iloc[i-1]+32-v.hidden.iloc[i-1] and r.n==v.n.iloc[i-1]
    if r.use and len(y)>=i+16:assert f.loc[r.tag,'post']==sum(y[i:i+16])
 if r.use:steps[r.tag]=(r.quant,len(y),int(r.i) if r.alarm else None)
res=pd.read_csv('associations.csv')
tests=0
for q in 'QK':
 x=pd.read_csv('risk_'+q+'.csv.gz')
 assert not x.duplicated(['uid','i']).any()
 assert x.groupby('uid').hit.sum().max()==1
 # Independently reconstruct every eligible risk set including controls that later trigger.
 for i in {j for k,n,j in steps.values() if k==q and j}:
    ids={tag for tag,(k,n,j) in steps.items() if k==q and n>=i and (not j or j>=i)}
    valid=sum(steps[tag][2]!=i for tag in ids)>=5
    assert set(x[x.i==i].tag)==(ids if valid else set())
    tests+=1
 # Independent direct least-squares fit with separate intercepts per check number.
 X=np.column_stack([x.hit,x.prior16,x.rate,np.log1p(x.depth),pd.get_dummies(x.bench,drop_first=True,dtype=float),pd.get_dummies(x.i,dtype=float)])
 weights=np.linalg.pinv(X)
 beta=weights@(x.native.values*100)
 r=res.query('family=="main" and spec=="adjusted" and q==@q').iloc[0]
 assert np.isclose(beta[0],r.beta,atol=1e-6)
 infl=pd.Series((x.native.values*100-X@beta)*weights[0],index=x.uid).groupby(level=0).sum()
 assert np.isclose(np.linalg.norm(infl)*np.sqrt(len(infl)/(len(infl)-1)),r.se,atol=1e-6)
 assert np.isclose(infl.sum(),0,atol=1e-6)
 assert x.hit.sum()==r.alarms
z=pd.read_csv('placebo_draws.csv.gz');pl=pd.read_csv('placebo.csv')
for r in pl.itertuples():
 assert np.isclose(z[r.q].mean(),r.expected)
 assert np.allclose(z[r.q].quantile([.025,.975]),[r.lo,r.hi])
assert (res.p<=res.family_holm+1e-8).all() and len(z)==20000
assert pd.read_csv('coverage.csv').gates.sum()==len(g)
log=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,catalog=len(a),gates=len(g),native=int(a.use.sum()),eligible=int(a.reason.eq('eligible').sum()),scanned=int(a.peak.notna().sum()),risksets=tests,refits=2,comparisons=len(res),placebos=len(z))
if not verify:Path('validation.json').write_bytes((json.dumps(log,indent=2)+'\n').encode())
print('H149 OK',log)

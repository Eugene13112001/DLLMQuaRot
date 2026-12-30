from pathlib import Path
import numpy as np,pandas as pd,os,json,sys,hashlib,math
from scipy.special import betaln
from scipy.stats import t
os.chdir(Path(__file__).parent)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
archive='--archive' in sys.argv
if archive:
 for item in Path('SHA256.txt').read_text().splitlines():
    digest,file=item.split('  ',1)
    assert sha(file)==digest,file
for f,h in json.loads(Path('inputs.json').read_text()).items():
 if f!='h115_full.zip':assert sha(f)==h,f
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7,equal_nan=True)
d=pd.read_csv('per_trace.csv')
p=pd.read_csv('panel.csv.gz')
g=pd.read_csv('gates.csv.gz',low_memory=False).sort_values(['tag','n'])
assert len(g)==171953 and len(d)==1412 and len(p)==8304
assert not g.duplicated(['tag','n']).any()
counts={k:np.isin(j.label,[1,3]).astype(int) for k,j in g.groupby('tag')}
end=p.i.to_numpy();prior=end-16
past=np.array([counts[r.tag][:r.i-16].sum() for r in p.itertuples()])
obs=np.array([counts[r.tag][r.i-16:r.i].sum() for r in p.itertuples()])
a=past+.5;b=prior-past+.5
sf=sum((obs<=k)*math.comb(16,k)*np.exp(betaln(a+k,b+16-k)-betaln(a,b)) for k in range(17))
check(sf,p['tail']);check(past,p.past);check(obs,p.count16)
check(a/(a+b),p.mu)
p['test']=(sf<=.10)&(obs/16>a/(a+b))
assert (p.hit==p.test).all() and (p.alert==p.test).all()
f=p[p.test].sort_values('i').drop_duplicates('tag')
check(d.tag.map(f.set_index('tag').i),d.first_i)
for r in d[d.ever].itertuples():
 end=int(r.first_i);seq=counts[r.tag];mu=(seq[:end-16].sum()+.5)/(end-15)
 k=1
 while end+16<=len(seq) and seq[end:end+16].mean()>mu:
    k+=1;end+=16
 assert k==r.run_windows and (end+16>len(seq))==r.censored
 assert (r.first_i+16>len(seq))==pd.isna(r.next_obs)
 if not pd.isna(r.next_obs):assert (k>1)==r.next_persist
z=np.load('tokens.npz',allow_pickle=False)
assert np.array_equal(d.tag,z['tags']) and np.array_equal(np.diff(z['offset']),d.length)
blocks=pd.read_csv('blocks.csv.gz').set_index(['tag','block'])
assert blocks.index.is_unique
lookup={key:idx for idx,key in enumerate(blocks.index)}
arr=blocks[['changes','opportunities']].to_numpy()
ids=z['ids']
off=dict(zip(z['tags'],z['offset']))
for row in p[p.has_text].sample(n=256,random_state=150).itertuples():
 for side,delta in [('before',-256),('after',32)]:
    first=row.block+delta
    start=off[row.tag]+first
    words=ids[start:start+256].tolist()
    grams=set(tuple(words[j:j+4]) for j in range(253))
    check(1-len(grams)/253,getattr(row,side+'_repeat'))
    c,o=arr[[lookup[(row.tag,j)] for j in range(first,first+256,32)]].sum(0)
    check(c/o,getattr(row,side+'_rev'))
effects=pd.read_csv('effects.csv')
main=effects[effects.family=='primary16']
assert len(main)==16
for r in main.itertuples():
 y='native' if r.target=='native' else 'd_'+r.target
 w=p[p.grade&(p['quant']==r.q)&p[y].notna()].copy()
 if r.stage=='onset':
    w=w[w.risk]
    n=w.groupby('i').event.transform('sum')
    w=w[(n>=1)&(w.groupby('i').event.transform('size')-n>=5)]
    X=[w.event,pd.get_dummies(w.i),w.logdepth,w.mu]
 else:
    w=w[w.age==1]
    X=[w.persist,np.ones(len(w)),np.log(w.i),w.logdepth,w.init_mu,w.init_excess]
 assert w[r.exposure].sum()==r.pos and len(w)==r.neg+r.pos
 bc=w.bench.value_counts()
 X=np.column_stack(X+[pd.get_dummies(w.bench.where(w.bench.map(bc)>=5,bc.index[0]),drop_first=True)]).astype(float)
 Y=w[y].to_numpy()*100
 coef=np.linalg.lstsq(X,Y,rcond=None)[0]
 res=Y-X@coef
 cov=np.linalg.inv(X.T@X)
 scores=pd.DataFrame(X*res[:,None]).groupby(w.uid.to_numpy()).sum().to_numpy()
 n=len(scores)
 se=np.sqrt((cov@scores.T@scores@cov)[0,0]*n/(n-1))
 check([coef[0],se,2*t.cdf(-abs(coef[0]/se),n-1)],[r.beta,r.se,r.p])
for tab in [main,pd.read_csv('dose.csv'),pd.read_csv('shuffle.csv'),pd.read_csv('local_shuffle.csv')]:
 ordered=tab.sort_values('p')
 check(np.maximum.accumulate(ordered.p.to_numpy()*np.arange(len(tab),0,-1)).clip(0,1),ordered.holm)
v=d[d.grade&d.windows.gt(0)]
info=dict(traces=len(d),tokens=len(z['ids']),checks=len(g),windows=len(p),windows_text=int(p.has_text.sum()),hits=int(p.hit.sum()),eligible=len(v),eligible_checks=int(v.gates.sum()),tasks=v.uid.nunique(),paired=int(v.uid.duplicated().sum()),ols_verified=len(main),segments_verified=512,tail_verified=len(p))
print(info)
if not archive:Path('validation.json').write_bytes((json.dumps(info,indent=2)+'\n').encode())

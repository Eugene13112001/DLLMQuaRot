import csv,json,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np

D=Path(__file__).resolve().parent
raw=(D/'source_rows.json').read_bytes()
print('SHA256',hashlib.sha256(raw).hexdigest())

ids=sorted((set(range(60,90))|set(range(2005,2065)))-{62})
methods=['qumix_k4v4','dllm_kvq_k4v4']
arms=[('low',0),('random',0),('random',1),('random',2)]

db={}
for r in json.loads(raw).values():
    k=(r['mode'],int(r['id']),r['arm'],int(r['seed']))
    assert k not in db and int(r['budget'])==4,k
    assert r['correct'] in (0,1) and r['control'] in (0,1)
    db[k]=r

assert set(db)=={
    (m,i,a,s) for m in methods for i in ids for a,s in arms
}

print('Verified',len(db),'runs | 89 IDs | pilot 62 excluded')

def save(name,rows):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def flip(x):
    dist=Counter({0:1})
    for v in x:
        if not v:
            continue
        nxt=Counter()
        for a,n in dist.items():
            nxt[a+int(v)]+=n
            nxt[a-int(v)]+=n
        dist=nxt
    return sum(
        n for a,n in dist.items()
        if abs(a)>=abs(sum(x))
    )/sum(dist.values())

rng=np.random.default_rng(20261216)
ix=rng.integers(0,89,size=(50000,89),dtype=np.int16)

def test(m,label,x,den):
    x=np.asarray(x,dtype=int)
    wins=int((x>0).sum())
    losses=int((x<0).sum())
    p=flip(x)

    if den==1:
        n=wins+losses
        exact=min(
            1.,
            2*sum(math.comb(n,k)
                  for k in range(min(wins,losses)+1))/2**n
        )
        assert abs(p-exact)<1e-12

    lo,hi=np.percentile(
        x[ix].mean(1)*100/den,[2.5,97.5]
    )

    return dict(
        method=m,comparison=label,
        wins=wins,losses=losses,
        ties=89-wins-losses,
        delta_pp=x.mean()*100/den,
        ci_low=lo,ci_high=hi,p=p
    )

def report(title,rows):
    last=0.
    for j,r in enumerate(sorted(rows,key=lambda a:a['p'])):
        last=max(last,min(1.,r['p']*(len(rows)-j)))
        r['holm']=last

    print('\n','='*70)
    print(title)
    print('='*70)

    for r in rows:
        print((
            '{method} {comparison} | W/L/T {wins}/{losses}/{ties} | '
            'delta {delta_pp:+.2f} pp | 95% CI [{ci_low:+.2f}, {ci_high:+.2f}] '
            '| p={p:.8f} Holm={holm:.8f}'
        ).format(**r))

        print('  Significant after Holm:',r['holm']<.05)

    save(title+'.csv',rows)

primary=[]
seeds=[]
detail=[]
vectors=[]

for m in methods:
    X=[]
    for i in ids:
        g=[db[m,i,a,s] for a,s in arms]
        assert len({int(r['control']) for r in g})==1

        L,A,B,C=[int(r['correct']) for r in g]
        X.append([L,A,B,C])

        detail.append(dict(
            method=m,id=i,
            control=g[0]['control'],
            low=L,R0=A,R1=B,R2=C,
            delta=(3*L-A-B-C)/3,
            **{name+'_file':r['file']
               for name,r in zip(['low','R0','R1','R2'],g)}
        ))

    X=np.array(X)
    x=3*X[:,0]-X[:,1:].sum(1)
    vectors.append(x)

    print('\n'+'='*70)
    print(m)
    print('='*70)

    print('Low/R0/R1/R2',X.sum(0).tolist())
    print('Low %.2f%% | mean Random %.2f%%' % (
        100*X[:,0].mean(),100*X[:,1:].mean()
    ))

    print('\nLow vs Random by ID')
    for v in [3,2,1,-1,-2,-3]:
        print(
            'delta %+.2f'%(v/3),
            [i for i,t in zip(ids,x) if t==v]
        )

    primary.append(test(m,'vs_mean3',x,3))

    for j in range(3):
        seeds.append(
            test(m,'vs_R'+str(j),X[:,0]-X[:,j+1],1)
        )

save('per_id.csv',detail)

report('primary',primary)
report('mcnemar',seeds)
report('exploratory',[
    test('both','mean_by_ID',vectors[0]+vectors[1],6)
])

print('\nBootstrap 50000 | seed 20261216')
print('Results:',D)

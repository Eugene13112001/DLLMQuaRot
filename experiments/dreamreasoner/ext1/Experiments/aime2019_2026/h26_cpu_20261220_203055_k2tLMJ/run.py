from pathlib import Path
import csv,json,gzip,hashlib,shutil,sys,subprocess,math
from collections import defaultdict,Counter
import numpy as np

O=Path(__file__).resolve().parent

D=Path('dream_omni30_k4v4_h17_h21_24576_v1')
V=Path('omni_math_cpu_v1/run_20261220_082447_ksOEgB/venv/bin/python')
T=Path('h25_cpu_20261220_201945_tfy17I')
H=Path('dream_h17_recent32_margin01_24576_v1')
A=Path('dream_h24a_qumix015_24576_v1')

M=['qumix_k4v4','dllm_kvq_k4v4']

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,L):
    if not L:return
    with (O/(name+'.csv')).open(
        'w',newline='',encoding='utf-8-sig'
    ) as f:
        w=csv.DictWriter(
            f,fieldnames=list(
                dict.fromkeys(k for r in L for k in r)
            )
        )
        w.writeheader()
        w.writerows(L)

print('H26 OFFLINE CPU ONLY')
print('Python',sys.version)
print('NumPy',np.__version__)

for name in [
    'pairs.csv','manifest.csv','windows.csv'
]:
    assert sha(T/name)==next(
        l.split()[0]
        for l in (T/'SHA256.txt').read_text().splitlines()
        if l.split()[-1]==name
    )
    shutil.copyfile(T/name,O/('h25_'+name))

for name in ['features.csv','labels.csv']:

    f=D/('aime_'+name)

    assert sha(f)==read(
        D/'protocol.json'
    )['sha'][f.name]

    shutil.copyfile(f,O/f.name)

W=['first','128','256','512']

cols=(
    'take top hidden_avg gap close low forced '
    'gate churn jump'
).split()

labels={
    (x['mode'],int(x['id'])):x
    for x in load(O/'aime_labels.csv')
}

features={
    (x['mode'],int(x['id']),x['window']):
    [float(x[c]) for c in cols]
    for x in load(O/'aime_features.csv')
    if x['window'] in W
}

rows=[]
extra=[]
manifest=[]
models=[]
scores=[]
preds=[]
tests=[]
risk=[]

def add24(f,r):

    if f.exists():

        d=read(f)

        assert d['margin_threshold']==.015
        assert int(d['id'])==r['id']
        assert sha(
            f.with_suffix('.jsonl.gz')
        )==d['trace_sha']

        extra.append(
            dict(
                **r,
                reused=int(d['reused']),
                h24a=(
                    int(d['correct'])
                    if r['ds']=='AIME' else None
                ),
                length=d['length'],
                sha=sha(f)
            )
        )

for x in load(O/'h25_pairs.csv'):

    i=int(x['id'])
    m=x['mode']
    y=labels[m,i]

    c,h,b=map(
        int,[x['control'],x['h17'],x['bf16']]
    )

    assert (c,h)==(
        int(y['control']),int(y['h17'])
    )

    assert int(y['bf_ge4096'])==(
        x['group']=='long'
    )

    r=dict(
        ds='AIME',
        id=i,
        mode=m,
        year=int(y['year']),
        difficulty='',
        long=int(y['bf_ge4096']),
        bf=b,
        c=c,
        h=h,
        early=int(x['early']),
        late=int(x['late']),
        delta=h-c
    )

    rows.append(r)

    if m==M[0]:
        add24(
            A/'aime'/f'{i}_{m}_h24a.json',
            r
        )

assert len(rows)==166

assert len(
    set((x['mode'],x['id']) for x in rows)
)==166

print('AIME verified',len(rows),flush=True)

G=O/'grade'
G.mkdir()

for name in ['grade.py','plan.json']:

    assert sha(D/name)==read(
        D/'protocol.json'
    )['sha'][name]

    shutil.copyfile(D/name,G/name)

plan=read(G/'plan.json')

jobs=[]
missing=[]

for i in plan:

    for arm in (
        ['bf16']
        +[
            m+'_'+a
            for m in M
            for a in ('control','h17')
        ]
        +[M[0]+'_h24a']
    ):

        f=(
            A/'omni'
            if arm.endswith('h24a')
            else D
        )/f'{i}_{arm}.json'

        if not f.exists():

            missing.append(
                dict(id=i,arm=arm)
            )

            continue

        shutil.copyfile(f,G/f.name)

        d=read(G/f.name)
        tr=f.with_suffix('.jsonl.gz')

        assert str(d['id'])==i
        assert d['arm']==arm
        assert len(d['token_ids'])==d['length']<=24576
        assert sha(tr)==d['trace_sha']

        jobs.append(
            dict(
                id=i,
                arm=arm,
                length=d['length'],
                nfe=d['nfe']
            )
        )

        manifest.append(
            dict(
                file=str(f),
                sha=sha(G/f.name),
                trace_sha=d['trace_sha']
            )
        )

        if not arm.endswith('_control'):
            continue

        n=0
        prev={}
        last=None
        v=[]

        with gzip.open(tr,'rt') as stream:

            for line in stream:

                x=json.loads(line)

                q=x['q']
                h=x['hidden']
                b=x['block']

                if last!=b:
                    prev={}

                now=dict(
                    zip(
                        h,
                        zip(x['tokens'],x['probs'])
                    )
                )

                common=now.keys()&prev.keys()

                pr=sorted(
                    x['probs'],reverse=True
                )

                t=pr[0]

                gap=(
                    t-pr[1]
                    if len(pr)>1 else 1.
                )

                v.append([
                    len(q),
                    t,
                    np.mean(pr),
                    gap,
                    gap<=.02,
                    t<=.6,
                    t<.9,
                    b>=32 and len(q)==1
                    and len(h)>1
                    and t<=.6 and gap<=.02,
                    sum(
                        now[j][0]!=prev[j][0]
                        for j in common
                    )/max(1,len(common)),
                    sum(
                        abs(now[j][1]-prev[j][1])
                        for j in common
                    )/max(1,len(common))
                ])

                for w in W:

                    if (
                        (w=='first' and not n)
                        or (
                            w!='first'
                            and n<int(w)<=n+len(q)
                        )
                    ):

                        features[
                            arm[:-8],int(i),w
                        ]=np.mean(v,axis=0).tolist()

                last=b
                prev=now
                n+=len(q)

                if n>=512:
                    break

save('grade/progress',jobs)
save('missing',missing)
save('manifest',manifest)

print('Omni saved generations',len(jobs))
print('Omni missing generations',len(missing))

assert not set(
    map(int,plan)
)&{
    r['id'] for r in rows
}

if jobs:

    subprocess.run(
        [
            str(V),'-I',
            str(G/'grade.py'),'all'
        ],
        check=True
    )

    grades={
        (x['id'],x['arm']):x
        for x in load(G/'per_id.csv')
    }

    for i,x in plan.items():

        for m in M:

            arms=[
                'bf16',
                m+'_control',
                m+'_h17'
            ]

            if not all(
                (i,k) in grades for k in arms
            ):
                continue

            b,c,h=[
                grades[i,k] for k in arms
            ]

            r=dict(
                ds='Omni',
                mode=m,
                id=int(i),
                year=0,
                difficulty=float(x['difficulty']),
                long=int(int(b['length'])>=4096),
                bf=int(b['correct']),
                c=int(c['correct']),
                h=int(h['correct']),
                delta=int(h['correct'])-int(c['correct']),
                grade_flags=[
                    u['grade_status']
                    for u in (b,c,h)
                ]
            )

            rows.append(r)

            arm=m+'_h24a'

            if (i,arm) in grades:

                g=grades[i,arm]
                f=G/f'{i}_{arm}.json'

                extra.append(
                    dict(
                        **r,
                        reused=int(read(f)['reused']),
                        h24a=int(g['correct']),
                        length=g['length'],
                        sha=sha(f)
                    )
                )

save('pairs',rows)
save('h24a',extra)

save(
    'features',
    [
        dict(
            mode=m,
            id=i,
            window=w,
            **dict(zip(cols,v))
        )
        for (m,i,w),v in features.items()
    ]
)

def auc(y,s):

    a=s[y==1]
    b=s[y==0]

    if not len(a)*len(b):
        return None

    d=a[:,None]-b[None,:]

    return round(
        float(
            np.mean(d>0)+.5*np.mean(d==0)
        ),4
    )

for m in M:

    for w in W:

        g=[
            x for x in rows
            if x['mode']==m
            and (m,x['id'],w) in features
        ]

        X=np.array([
            features[m,x['id'],w] for x in g
        ])

        years=np.array([
            x['year'] for x in g
        ])

        for key in ['error','benefit','long']:

            y=np.array([
                1-x['c']
                if key=='error'
                else x['delta']
                if key=='benefit'
                else x['long']
                for x in g
            ])

            z=np.zeros(len(y))

            for yr in np.unique(years):

                tr=(years!=0)&(years!=yr)

                mu=X[tr].mean(0)
                sd=X[tr].std(0)

                sd[sd<1e-8]=1

                Z=np.c_[
                    np.ones(len(g)),
                    (X-mu)/sd
                ]

                a=Z[tr]

                reg=np.eye(a.shape[1])*10
                reg[0,0]=0

                beta=np.linalg.solve(
                    a.T@a+reg,
                    a.T@y[tr]
                )

                z[years==yr]=Z[years==yr]@beta

                models.append(
                    dict(
                        mode=m,
                        window=w,
                        target=key,
                        held=int(yr),
                        mu=mu.tolist(),
                        sd=sd.tolist(),
                        beta=beta.tolist()
                    )
                )

            for x,t in zip(g,z):

                preds.append(
                    dict(
                        ds=x['ds'],
                        mode=m,
                        id=x['id'],
                        window=w,
                        target=key,
                        score=t
                    )
                )

                if key=='error' and w=='first':
                    x['risk']=float(t)

            for ds,mask in [
                ('AIME',years>0),
                ('Omni',years==0)
            ]:

                if not mask.sum():
                    continue

                sel=(
                    mask&(y!=0)
                    if key=='benefit'
                    else mask
                )

                scores.append(
                    dict(
                        ds=ds,
                        mode=m,
                        window=w,
                        target=key,
                        n=int(sel.sum()),
                        auc=auc(y[sel],z[sel])
                    )
                )

save('scores',scores)
save('predictions',preds)

(O/'models.json').write_text(
    json.dumps(models)
)

def adjusted(g,fields,arm):

    blocks=defaultdict(list)

    for r in g:
        blocks[
            tuple(r[k] for k in fields)
        ].append(r)

    dist=Counter({0:1})

    N=0
    obs=expected=den=0

    for v in blocks.values():

        n=len(v)
        k=sum(x['long'] for x in v)

        if not 0<k<n:
            continue

        N+=n
        den+=k*(n-k)/n

        a=[
            x[arm]-x['c']
            for x in v
        ]

        obs+=sum(
            y*x['long']
            for y,x in zip(a,v)
        )

        expected+=k*sum(a)/n

        w=a.count(1)
        l=a.count(-1)
        t=n-w-l

        null=Counter()

        for u in range(w+1):

            for j in range(l+1):

                if 0<=k-u-j<=t:

                    null[u-j]+=(
                        math.comb(w,u)
                        *math.comb(l,j)
                        *math.comb(t,k-u-j)
                    )

        d=Counter()

        for x,b in dist.items():
            for y,c in null.items():
                d[x+y]+=b*c

        dist=d

    if not N:
        return None

    p=sum(
        b for x,b in dist.items()
        if abs(x-expected)>=abs(obs-expected)-1e-10
    )/sum(dist.values())

    return dict(
        n_overlap=N,
        delta_pp=100*(obs-expected)/den,
        p=p
    )

for ds in ['AIME','Omni']:

    for m in M:

        g=[
            r for r in rows
            if r['ds']==ds
            and r['mode']==m
        ]

        if not g:
            continue

        for r in g:

            r['risk_bin']=int(r['risk']>=.5)

            r['level']=(
                r['year']
                if ds=='AIME'
                else int(r['difficulty'])
            )

        print()
        print('='*72)
        print(ds,m,'n',len(g))
        print('='*72)

        for long in [0,1]:

            a=[
                r for r in g
                if r['long']==long
            ]

            if not a:
                continue

            n=len(a)
            w=sum(r['delta']==1 for r in a)
            l=sum(r['delta']==-1 for r in a)
            c=sum(r['c'] for r in a)

            risk.append(
                dict(
                    ds=ds,
                    mode=m,
                    long=long,
                    n=n,
                    control=c,
                    h17=c+w-l,
                    errors=n-c,
                    fixed=w,
                    spoiled=l,
                    recovery=w/(n-c) if n>c else '',
                    damage=l/c if c else '',
                    delta_pp=100*(w-l)/n
                )
            )

            print(
                'long' if long else 'short',
                c,'->',c+w-l,'of',n,
                'fixed',w,'/',n-c,
                'spoiled',l,'/',c
            )

        for arm in (
            ['h','early','late']
            if ds=='AIME'
            else ['h']
        ):

            for fields in [
                [],
                ['level'],
                ['risk_bin'],
                ['bf'],
                ['c'],
                ['c','bf'],
                ['c','level'],
                ['c','risk_bin']
            ]:

                v=adjusted(g,fields,arm)

                if v:

                    tests.append(
                        dict(
                            ds=ds,
                            mode=m,
                            arm=arm,
                            adjust='+'.join(fields) or 'raw',
                            **v
                        )
                    )

save('risk',risk)
save('analysis_rows',rows)

v=0

for j,r in enumerate(
    sorted(tests,key=lambda x:x['p'])
):

    v=max(
        v,
        min(1,r['p']*(len(tests)-j))
    )

    r['holm']=v

save('adjusted',tests)

print()
print('='*72)
print('H17 LENGTH EFFECT AFTER ADJUSTMENT')
print('Dataset | Mode | Adjustment | N | Delta pp | p | Holm')
print('='*72)

for r in tests:

    if r['arm']=='h':

        print(
            r['ds'],
            r['mode'],
            r['adjust'],
            r['n_overlap'],
            round(r['delta_pp'],2),
            round(r['p'],4),
            round(r['holm'],4)
        )

print()
print('='*72)
print('PREDICTION RESULTS')
print('Dataset | Mode | Window | Target | N | AUC')
print('='*72)

for x in scores:
    print(*x.values())

print()
print('='*72)
print('H24-A AVAILABLE SNAPSHOT')
print('='*72)

for ds in ['AIME','Omni']:

    g=[x for x in extra if x['ds']==ds]

    if not g:
        continue

    print(
        ds,
        'n',len(g),
        'control',sum(x['c'] for x in g),
        'H17',sum(x['h'] for x in g),
        'H24A',sum(x['h24a'] for x in g),
        'reused',sum(x['reused'] for x in g)
    )

print()
print('H24-A snapshot',len(extra))
print('Reused',sum(x['reused'] for x in extra))
print('H26 COMPLETE')
print('Exploratory associations only.')
print('Benefit AUC uses changed outcomes only.')

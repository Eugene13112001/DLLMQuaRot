import csv,gzip,json,hashlib,zipfile,math,shutil,sys
from pathlib import Path
from statistics import mean
from collections import defaultdict,Counter

O=Path(__file__).resolve().parent

H=Path('dream_h17_recent32_margin01_24576_v1')
J=Path('dream_h20_h17_split4096_24576_v1')
F=Path('dream_aime89_native_bf16_arithmetic_v1')
R=Path('h24_cpu_20261220_194027_fVUvWe')
A=Path('dream_h24a_qumix015_24576_v1/aime')

M=['qumix_k4v4','dllm_kvq_k4v4']

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    if not rows:return
    with (O/(name+'.csv')).open(
        'w',newline='',encoding='utf-8-sig'
    ) as f:
        w=csv.DictWriter(
            f,fieldnames=list(
                dict.fromkeys(k for r in rows for k in r)
            )
        )
        w.writeheader()
        w.writerows(rows)

def tail(x):
    for k in range(1,min(512,len(x)//3)+1):
        n=max(128,3*k)
        if len(x)>=n and x[-n+k:]==x[-n:-k]:
            return k
    return 0

def exact(w,l):
    n=w+l
    return min(
        1.,
        2*sum(
            math.comb(n,k)
            for k in range(min(w,l)+1)
        )/2**n
    )

def holm(rows):
    v=0
    for j,r in enumerate(
        sorted(rows,key=lambda x:x['p'])
    ):
        v=max(v,min(1,r['p']*(len(rows)-j)))
        r['holm']=v

P=load(J/'paired.csv')

assert len(P)==len(
    set((r['mode'],r['id']) for r in P)
)==166

shutil.copyfile(J/'paired.csv',O/'source_h20.csv')

for name in [
    'manifest.csv','checks.jsonl.gz','per_id.csv'
]:
    f=R/name

    assert sha(f)==next(
        x.split()[0]
        for x in (R/'SHA256.txt').read_text().splitlines()
        if x.split()[-1]==name
    )

    shutil.copyfile(f,O/('source24_'+name))

hist=defaultdict(list)

with gzip.open(
    O/'source24_checks.jsonl.gz','rt'
) as f:
    for line in f:
        x=json.loads(line)
        hist[
            x['dataset'],x['mode'],int(x['id'])
        ].append(x)

sources=[]
pairs=[]
windows=[]
sim=[]
tests=[]
inter=[]
drift=[]

snap=set(A.glob('*_qumix_k4v4_h24a.json'))

print('H25 OFFLINE CPU ONLY')
print('H24-A AIME snapshot',len(snap))
print('H24 archived traces',len(hist))
print('H24 checks',sum(map(len,hist.values())))
print('H20 pairs',len(P),flush=True)

def scan(p,arm,m,i,cut):

    d=read(p)
    tr=p.with_suffix('.jsonl.gz')
    tok=d['token_ids']

    assert int(d['id'])==i,p
    assert len(tok)==d['length']<=24576,p
    assert sha(tr)==d['trace_sha'],p

    if arm=='h24a':
        assert d['margin_threshold']==.015
    else:
        assert d['mode']==m

    seen={}
    total=Counter()
    bins=defaultdict(Counter)

    with gzip.open(tr,'rt') as f:

        for j,line in enumerate(f,1):

            x=json.loads(line)
            n=len(seen)
            q=x['q']
            ch=x['chosen']
            h=x['hidden']

            b=bins[n//4096]

            b['passes']+=1
            b['tokens']+=len(ch)

            active=(
                arm not in ('early','late')
                or ((n<4096)==(arm=='early'))
            )

            assert x.get('committed_before',n)==n
            assert x.get('active',active)==active

            expected=q

            if 'local' in x:

                assert active

                if arm=='h17':

                    y=hist[
                        'AIME',m,i
                    ][total['checks']]

                    assert y['pass_no']==j
                    assert y['before']==n
                    assert y['margin']==x['margin']
                    assert y['chosen']==ch

                total['checks']+=1
                b['checks']+=1

                a=h.index(q[0])
                pr=x['probs']
                pp=x['local_probs']

                b['shift']+=abs(pp[a]-pr[a])
                b['peak']+=max(pp)-max(pr)

                if x['local']!=q[0]:

                    b['prop']+=1
                    total['proposed']+=1

                    if x['margin']>=cut:
                        expected=[x['local']]

            assert ch==expected,(p,j)

            b['swaps']+=int(ch!=q)
            total['changed']+=int(ch!=q)

            for k in ch:

                pos=x['block']+k

                assert pos>=0 and pos not in seen

                seen[pos]=x['tokens'][h.index(k)]

    assert j==d['passes'],p

    assert all(
        total[k]==d[k]
        for k in ['checks','proposed','changed']
    ),p

    assert all(
        seen.get(k)==v
        for k,v in enumerate(tok)
    ),p

    cyc=tail(tok)

    meta=dict(
        mode=m,
        id=i,
        arm=arm,
        length=len(tok),
        cycle=cyc,
        correct=int(d['correct'])
    )

    sources.append(
        dict(
            **meta,
            file=str(p),
            json_sha=sha(p),
            trace_sha=d['trace_sha'],
            origin=d.get(
                'origin',
                'reused' if d.get('reused') else 'generated'
            ),
            nfe=d['nfe'],
            **total
        )
    )

    for k,b in bins.items():

        windows.append(
            dict(
                **meta,
                window=k,
                start=k*4096,
                full=int(len(tok)>=(k+1)*4096),
                **{
                    u:b[u]
                    for u in [
                        'tokens','passes','checks',
                        'prop','swaps'
                    ]
                },
                shift_pp=(
                    100*b['shift']/b['checks']
                    if b['checks'] else ''
                ),
                peak_pp=(
                    100*b['peak']/b['checks']
                    if b['checks'] else ''
                )
            )
        )

    return cyc

for n,r in enumerate(P,1):

    m=r['mode']
    i=int(r['id'])

    p=H/f'{i}_{m}.json'
    d=read(p)

    bf=read(F/f'{i}_bf16_control.json')

    group=(
        'long'
        if len(bf['token_ids'])>=4096
        else 'short'
    )

    assert group==r['group']

    v=dict(
        mode=m,
        id=i,
        group=group,
        **{
            k:int(r[k])
            for k in [
                'bf16','control','h17','early','late'
            ]
        }
    )

    assert (
        v['control'],v['h17']
    )==(
        int(d['control']),int(d['correct'])
    )

    v['outcome']=[
        'wrong','fixed','spoiled','right'
    ][2*v['control']+v['h17']]

    for arm in ['h17','early','late','h24a']:

        f=(
            p if arm=='h17'
            else J/f'{i}_{m}_{arm}.json'
        )

        if arm=='h24a':

            f=A/f'{i}_{m}_h24a.json'

            if f not in snap:
                continue

            v[arm]=int(read(f)['correct'])

        v[arm+'_cycle']=scan(
            f,arm,m,i,
            .015 if arm=='h24a' else .01
        )

        assert v[arm]==sources[-1]['correct']

    assert len(hist['AIME',m,i])==d['checks']

    pairs.append(v)

    if n%10==0:
        print('Verified',n,'/166',flush=True)

save(
    'h24a_snapshot',
    [x for x in pairs if 'h24a' in x]
)

save('pairs',pairs)
save('windows',windows)
save('manifest',sources)

for (ds,m,i),xx in hist.items():

    for label,t1,t2 in [
        ('H17',.01,.01),
        ('strict_early',.015,.01),
        ('strict_late',.01,.015),
        ('relax_late',.01,.005),
        ('strict_all',.015,.015)
    ]:

        ev=[x for x in xx if x['proposed']]

        take=[
            x['margin']>=(
                t1 if x['before']<4096 else t2
            )
            for x in ev
        ]

        dif=[
            x for x,b in zip(ev,take)
            if b!=x['accepted']
        ]

        sim.append(
            dict(
                dataset=ds,
                mode=m,
                id=i,
                rule=label,
                swaps=sum(take),
                added=sum(
                    b and not x['accepted']
                    for x,b in zip(ev,take)
                ),
                removed=sum(
                    not b and x['accepted']
                    for x,b in zip(ev,take)
                ),
                first_before=(
                    dif[0]['before'] if dif else ''
                ),
                unchanged=int(not dif)
            )
        )

save('frozen',sim)

profiles=[]

for m in M:

    for group in [
        'fixed','spoiled','right','wrong'
    ]:

        ids={
            x['id'] for x in pairs
            if x['mode']==m
            and x['outcome']==group
        }

        for clean in [False,True]:

            for k in range(6):

                g=[
                    x for x in windows
                    if x['mode']==m
                    and x['arm']=='h17'
                    and x['id'] in ids
                    and x['window']==k
                    and (not clean or not x['cycle'])
                ]

                if not g:
                    continue

                N=sum(x['tokens'] for x in g)

                profiles.append(
                    dict(
                        mode=m,
                        outcome=group,
                        no_tail_cycle=clean,
                        window=k,
                        n=len(g),
                        tokens=N,
                        **{
                            u:1000*sum(
                                x[u] for x in g
                            )/N
                            for u in [
                                'checks','prop','swaps'
                            ]
                        }
                    )
                )

save('profiles',profiles)

for m in M:

    g=[x for x in pairs if x['mode']==m]

    assert len(g)==83

    print()
    print('='*72)
    print(m)
    print('='*72)
    print('BF16 groups | n control early late H17')

    for group in ['all','short','long']:

        sub=[
            x for x in g
            if group=='all' or x['group']==group
        ]

        print(
            group,len(sub),
            *[
                sum(x[k] for x in sub)
                for k in [
                    'control','early','late','h17'
                ]
            ]
        )

    for a,b in [
        ('h17','control'),
        ('early','control'),
        ('late','control'),
        ('h17','early'),
        ('h17','late'),
        ('early','late')
    ]:

        pool=[x for x in g if a in x]

        if not pool:
            continue

        for group in ['all','short','long']:

            sub=[
                x for x in pool
                if group=='all' or x['group']==group
            ]

            if not sub:
                continue

            w=[
                x['id'] for x in sub
                if x[a]>x[b]
            ]

            l=[
                x['id'] for x in sub
                if x[a]<x[b]
            ]

            tests.append(
                dict(
                    mode=m,
                    group=group,
                    contrast=a+'-'+b,
                    n=len(sub),
                    delta_pp=100*(len(w)-len(l))/len(sub),
                    wins=w,
                    losses=l,
                    p=exact(len(w),len(l))
                )
            )

        y=[x[a]-x[b] for x in g]

        N=len(y)

        L=sum(
            x['group']=='long' for x in g
        )

        v=sum(
            x[a]-x[b]
            for x in g
            if x['group']=='long'
        )

        W=y.count(1)
        B=y.count(-1)
        Z=N-W-B

        num=sum(
            math.comb(W,w)
            *math.comb(B,l)
            *math.comb(Z,L-w-l)
            for w in range(W+1)
            for l in range(B+1)
            if 0<=L-w-l<=Z
            and abs(
                N*(w-l)-L*sum(y)
            )>=abs(
                N*v-L*sum(y)
            )
        )

        inter.append(
            dict(
                mode=m,
                contrast=a+'-'+b,
                long_minus_short_pp=100*(
                    v/L-(sum(y)-v)/(N-L)
                ),
                p=num/math.comb(N,L)
            )
        )

    for clean in [False,True]:

        idx={
            (x['id'],x['window']):x
            for x in windows
            if x['mode']==m
            and x['arm']=='h17'
            and x['full']
            and (not clean or not x['cycle'])
        }

        for key in [
            'checks','prop','swaps',
            'shift_pp','peak_pp'
        ]:

            xy=[
                (idx[i,0][key],idx[i,1][key])
                for i,k in idx
                if k==1
                and idx[i,0][key]!=''
                and idx[i,1][key]!=''
            ]

            if not xy:
                continue

            up=sum(b>a for a,b in xy)
            down=sum(b<a for a,b in xy)

            scale=(
                1 if key.endswith('pp')
                else 1000/4096
            )

            drift.append(
                dict(
                    mode=m,
                    no_tail_cycle=clean,
                    metric=key,
                    n=len(xy),
                    first=mean(
                        a for a,b in xy
                    )*scale,
                    second=mean(
                        b for a,b in xy
                    )*scale,
                    up=up,
                    down=down,
                    p=exact(up,down)
                )
            )

for name,data in [
    ('contrasts',tests),
    ('interaction',inter),
    ('drift',drift)
]:

    holm(data)
    save(name,data)

    print()
    print('='*72)
    print(name)
    print('='*72)

    if data:
        print(' | '.join(data[0].keys()))

    for r in data:

        if name!='contrasts' or r['group']=='all':

            print(
                ' | '.join(
                    str(
                        round(v,5)
                        if isinstance(v,float)
                        else v
                    )
                    for v in r.values()
                )
            )

print()
print('='*72)
print('H25 FROZEN POLICY SIMULATION')
print('='*72)

for ds in ['AIME','Omni']:

    for m in M:

        print()
        print(ds,m)

        for rule in [
            'H17','strict_early','strict_late',
            'relax_late','strict_all'
        ]:

            g=[
                x for x in sim
                if x['dataset']==ds
                and x['mode']==m
                and x['rule']==rule
            ]

            print(
                rule,
                'n',len(g),
                'swaps',sum(x['swaps'] for x in g),
                'added',sum(x['added'] for x in g),
                'removed',sum(x['removed'] for x in g),
                'unchanged',sum(x['unchanged'] for x in g)
            )

print()
print('Verified',len(sources),'traces')
print('Frozen rules do not predict accuracy')
print('H25 CPU COMPLETE')

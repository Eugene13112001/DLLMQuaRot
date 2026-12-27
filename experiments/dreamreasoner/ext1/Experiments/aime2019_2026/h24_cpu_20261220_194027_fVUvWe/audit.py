import csv
import gzip
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean,quantiles

O=Path(__file__).resolve().parent

A=Path('dream_h17_recent32_margin01_24576_v1')
D=Path('dream_omni30_k4v4_h17_h21_24576_v1')

M=['qumix_k4v4','dllm_kvq_k4v4']

I=sorted(
    (set(range(63,90))|set(range(2007,2065)))
    -{2035,2036}
)

T=[
    0,.005,.01,.015,.02,.025,
    .03,.04,.05,.075,.1
]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name,rows):
    if rows:
        with (O/name).open(
            'w',newline='',encoding='utf-8-sig'
        ) as f:
            w=csv.DictWriter(
                f,fieldnames=list(rows[0])
            )
            w.writeheader()
            w.writerows(rows)

jobs=[
    ('AIME',m,i,A/f'{i}_{m}.json')
    for m in M for i in I
]

if (D/'plan.json').exists():
    for m in M:
        for i in json.loads(
            (D/'plan.json').read_bytes()
        ):
            p=D/f'{i}_{m}_h17.json'
            if p.is_file():
                jobs.append(('Omni',m,int(i),p))

print('H24 OFFLINE CPU ONLY')
print(sys.version)
print('AIME',len(I),'IDs x 2')
print('Omni',len(jobs)-166,'saved traces')
print('Total',len(jobs))
print('Thresholds',T)

rows=[]
manifest=[]
margins={}

with gzip.open(
    O/'checks.jsonl.gz','wt',encoding='utf8'
) as out:

    for n,(ds,m,i,p) in enumerate(jobs,1):

        d=json.loads(p.read_bytes())
        tr=p.with_suffix('.jsonl.gz')
        L=d['length']

        assert int(d['id'])==i,p
        assert len(d['token_ids'])==L<=24576 and L>0,p
        assert sha(tr)==d['trace_sha'],p

        if ds=='AIME':
            assert d['mode']==m and d['budget']==24576,p
        else:
            assert d['arm']==m+'_h17',p

        meta=dict(dataset=ds,mode=m,id=i)

        seen={}
        events=[]
        checks=0

        with gzip.open(tr,'rt') as f:
            for j,line in enumerate(f,1):

                x=json.loads(line)

                b,h,q,k,pr=[
                    x[t] for t in (
                        'block','hidden','q',
                        'chosen','probs'
                    )
                ]

                top=max(pr)

                eligible=(
                    b>=32
                    and len(q)==1
                    and len(h)>1
                    and top<=.60
                    and top-sorted(pr)[-2]<=.02
                )

                assert eligible==('local' in x),(p,j)

                if eligible:

                    checks+=1
                    pp=x['local_probs']

                    z=min(
                        range(len(h)),
                        key=lambda u:(
                            -pp[u],
                            h[u]!=q[0],
                            h[u]
                        )
                    )

                    gap=pp[z]-sorted(pp)[-2]

                    assert h[z]==x['local'],(p,j)
                    assert abs(
                        gap-x['margin']
                    )<1e-10,(p,j)

                    proposed=h[z]!=q[0]
                    take=proposed and gap>=.01

                    assert k==(
                        [h[z]] if take else q
                    ),(p,j)

                    if proposed:
                        events.append(
                            (gap,j,len(seen),take)
                        )
                        margins.setdefault(
                            (ds,m),[]
                        ).append(gap)

                    out.write(
                        json.dumps(
                            dict(
                                **meta,
                                pass_no=j,
                                before=len(seen),
                                proposed=proposed,
                                accepted=take,
                                **x
                            )
                        )+'\n'
                    )

                else:
                    assert k==q,(p,j)

                for pos in k:
                    assert b+pos>=0
                    assert b+pos not in seen
                    seen[b+pos]=x['tokens'][h.index(pos)]

        assert all(
            seen.get(t)==v
            for t,v in enumerate(d['token_ids'])
        ),p

        original=sum(e[3] for e in events)

        assert (
            j,checks,len(events),original
        )==tuple(
            d[t] for t in (
                'passes','checks','proposed','changed'
            )
        ),p

        manifest.append(
            dict(
                **meta,
                file=str(p),
                json_sha=sha(p),
                trace_sha=d['trace_sha'],
                passes=j,
                length=L,
                checks=checks,
                proposed=len(events),
                swaps=original,
                control=d.get('control',''),
                h17=d.get('correct','')
            )
        )

        for t in T:

            add=[
                e for e in events
                if e[0]>=t and not e[3]
            ]

            drop=[
                e for e in events
                if e[0]<t and e[3]
            ]

            diff=add+drop

            count=original+len(add)-len(drop)

            rows.append(
                dict(
                    **meta,
                    threshold=t,
                    length=L,
                    checks=checks,
                    proposals=len(events),
                    original=original,
                    swaps=count,
                    per1000=count*1000/L,
                    added=len(add),
                    removed=len(drop),
                    early=sum(
                        g>=t and a<4096
                        for g,_,a,_ in events
                    ),
                    first_pass=diff[0][1] if diff else '',
                    before=diff[0][2] if diff else '',
                    unchanged=int(not diff)
                )
            )

        if n%10==0:
            print('Verified',n,'/',len(jobs))

save('manifest.csv',manifest)
save('per_id.csv',rows)

stats=[]
dist=[]

for ds in ['AIME','Omni']:

    for m in M:

        g=[
            r for r in rows
            if r['dataset']==ds and r['mode']==m
        ]

        if not g:
            continue

        v=margins.get((ds,m),[])

        print()
        print('='*72)
        print(ds,m,'proposals',len(v))
        print('='*72)

        if len(v)>1:

            qs=quantiles(
                v,n=100,method='inclusive'
            )

            dist.append(
                dict(
                    dataset=ds,
                    mode=m,
                    n=len(v),
                    **{
                        'p'+str(q):qs[q-1]
                        for q in [10,25,50,75,90,95,99]
                    }
                )
            )

            print(
                'Margin percentiles',
                {
                    q:round(qs[q-1],6)
                    for q in [10,25,50,75,90,95,99]
                }
            )

        print()
        print(
            'margin | swaps | mean/1k | added | removed | unchanged'
        )

        for t in T:

            u=[
                r for r in g
                if r['threshold']==t
            ]

            def total(k):
                return sum(r[k] for r in u)

            rate=mean(
                r['per1000'] for r in u
            )

            stats.append(
                dict(
                    dataset=ds,
                    mode=m,
                    threshold=t,
                    n=len(u),
                    checks=total('checks'),
                    proposals=total('proposals'),
                    swaps=total('swaps'),
                    mean_per1000=rate,
                    added=total('added'),
                    removed=total('removed'),
                    early=total('early'),
                    late=total('swaps')-total('early'),
                    unchanged=total('unchanged')
                )
            )

            print(
                f"{t:.3f} "
                f"{total('swaps'):6} "
                f"{rate:8.3f} "
                f"{total('added'):6} "
                f"{total('removed'):6} "
                f"{total('unchanged')}/{len(u)}"
            )

save('summary.csv',stats)
save('margins.csv',dist)

def base(m):
    return next(
        r for r in stats
        if r['dataset']=='AIME'
        and r['mode']==m
        and r['threshold']==.01
    )

assert [
    base(m)['n'] for m in M
]==[83,83]

assert [
    base(m)['swaps'] for m in M
]==[2915,2247]

target=base(M[1])['mean_per1000']

best=min(
    (
        r for r in stats
        if r['dataset']=='AIME'
        and r['mode']==M[0]
    ),
    key=lambda r:abs(
        r['mean_per1000']-target
    )
)

print()
print('='*72)
print('H24 CALIBRATION')
print('='*72)

print('Reference dLLM-KVQ margin=.01')
print('Target swaps/1000',round(target,5))
print('Closest QuMix threshold',best['threshold'])
print('QuMix swaps/1000',round(best['mean_per1000'],5))
print('QuMix removed swaps',best['removed'])
print('QuMix unchanged IDs',best['unchanged'])
print('QuMix changed IDs',best['n']-best['unchanged'])

print()
print('Original H17 verified against H22')
print('QuMix 2915 swaps')
print('dLLM-KVQ 2247 swaps')
print('Total 5162 swaps')

print()
print('Frozen H17 states only.')
print('Accuracy after a different decision is unknown.')
print('Verified',len(manifest),'traces')

sys.stdout.flush()

with (O/'SHA256.txt').open('w') as f:
    for p in sorted(O.iterdir()):
        if p.is_file() and p.name!='SHA256.txt':
            print(sha(p),p.name,file=f)

archive=O.with_suffix('.zip')

with zipfile.ZipFile(
    archive,'x',zipfile.ZIP_DEFLATED
) as z:
    for p in sorted(O.iterdir()):
        if p.is_file():
            z.write(p,p.name)

with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None

print('ZIP OK',archive,sha(archive),file=sys.stderr)


import csv,json,gzip,hashlib,zipfile,math
from pathlib import Path
from collections import Counter,defaultdict
from itertools import zip_longest

D=Path(__file__).resolve().parent
H=Path('dream_h9_selective060_v1')
C=Path('dream_aime90_bf_rank_k4v4_v1')

def files(a):
    return {
        f.name[:-len(a)-6]:f
        for f in H.glob('[0-9]*_k4v4_'+a+'.json')
        if not f.name.startswith('62_')
    }

S,R=files('selective'),files('random')
print('Only S',S.keys()-R.keys(),'Only R',R.keys()-S.keys())
keys=S.keys()&R.keys()

print('Pairs',len(keys),'IDs',len({k.split('_')[0] for k in keys}))
assert keys

def read(f):
    return json.loads(f.read_bytes())

def write(name,x):
    if not x:return
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=x[0])
        w.writeheader()
        w.writerows(x)

def trace(f,d):
    t=f.with_suffix('.jsonl.gz')
    assert hashlib.sha256(t.read_bytes()).hexdigest()==d['trace_sha'],t
    with gzip.open(t) as g:
        for line in g:
            yield json.loads(line)

rows=[]
events=[]

for key in sorted(keys):
    s,r,c=map(read,[S[key],R[key],C/(key+'_control.json')])

    for d in [s,r,c]:
        assert str(d['id'])+'_'+d['mode']==key
        assert d['gold']==c['gold']
        assert d['correct']==(d['pred'] in d['gold'])

    assert s['key']==r['key']

    sch=set(r['schedule'])
    assert len(sch)==s['stats']['bf_calls']
    assert all(1<=n<=s['stats']['eligible'] for n in sch)

    y=int(r['correct'])-int(s['correct'])

    a=dict(
        key=key,id=s['id'],mode=s['mode'],
        delta=y,control=int(c['correct']),
        baseline=c['pred']
    )

    x,z=s['token_ids'],r['token_ids']
    diff=next(
        (i for i,(l,h) in enumerate(zip_longest(x,z)) if l!=h),
        -1
    )

    a.update(
        diff=diff,first='',step='',hidden='',top='',
        gap='',defer='',promote='',first_block_diff=''
    )

    cnt={'S':Counter(),'R':Counter()}

    for u,v in zip_longest(trace(S[key],s),trace(R[key],r)):
        common=not a['first'] and u is not None and v is not None

        if common and (u[:3]!=v[:3] or u[5:8]!=v[5:8]):
            a['first']='state_mismatch'
            common=False

        for arm,t in [('S',u),('R',v)]:
            if t is None:
                continue

            b,step,q,bf,ch,h,tok,p,bt,bp=t
            w=cnt[arm]
            top=max(p)

            if top>=.9 or len(q)!=1 or len(h)<2:
                assert bf is None and q==ch
                continue

            w['eligible']+=1
            call=bf is not None

            assert call==(
                top<=.6 if arm=='S'
                else w['eligible'] in sch
            ),(key,arm,step)

            if not call:
                continue

            w['bf_calls']+=1

            if ch==q:
                continue

            w['changed']+=1
            j,k=h.index(q[0]),h.index(ch[0])
            gap=p[j]-p[k]

            w['early']+=len(h)>=24
            w['low']+=top<=.6
            w['digit']+=15<=tok[j]<=24
            w['gap']+=gap

            events.append(dict(
                key=key,arm=arm,block=b,step=step,
                hidden=len(h),top=top,gap=gap,
                defer=b+q[0],promote=b+ch[0],
                token=tok[j],other=tok[k]
            ))

            if common and u[4]!=v[4]:
                a.update(
                    first=arm,step=step,
                    hidden=len(h),top=top,gap=gap,
                    defer=b+q[0],promote=b+ch[0],
                    first_block_diff=int(diff>=0 and b<=diff<b+32)
                )

    for arm,d in [('S',s),('R',r)]:
        w=cnt[arm]
        for k in ['eligible','bf_calls','changed','early',
                  'low','digit','gap']:
            if k in ['eligible','bf_calls','changed']:
                assert w[k]==d['stats'][k],(key,arm,k)
            a[arm+k]=w[k]

        a.update({
            arm:int(d['correct']),
            arm+'pred':d['pred'],
            arm+'len':d['length'],
            arm+'nfe':d['nfe'],
            arm+'file':str((S if arm=='S' else R)[key].resolve())
        })

    a['balanced']=a['Sbf_calls']==a['Rbf_calls']
    a['unused']=a['Sbf_calls']-a['Rbf_calls']
    a['extra']=max(0,a['Religible']-a['Seligible'])

    rows.append(a)

    if len(rows)%10==0:
        print('Verified',len(rows),flush=True)

write('pairs.csv',rows)
write('swaps.csv',events)

def show(label,g):
    if not g:return
    w=sum(a['delta']==1 for a in g)
    l=sum(a['delta']==-1 for a in g)
    print(
        label,'n',len(g),'C/S/R',
        *[sum(a[k] for a in g) for k in ['control','S','R']],
        'R wins/losses',w,l
    )

for m in ['all','qumix_k4v4','dllm_kvq_k4v4']:
    g=[a for a in rows if m=='all' or a['mode']==m]
    if not g:continue

    print('\n'+'='*65)
    print(m)
    print('='*65)

    show('All',g)
    show('Equal calls',[a for a in g if a['balanced']])
    show('Fewer calls R',[a for a in g if not a['balanced']])

    show('Both parsed',[
        a for a in g
        if a['Spred'] is not None and a['Rpred'] is not None
    ])

    show('First swap S',[a for a in g if a['first']=='S'])
    show('First swap R',[a for a in g if a['first']=='R'])

    print('First',Counter(a['first'] for a in g))

    for arm in 'SR':
        def total(k):
            return sum(a[arm+k] for a in g)

        n=max(1,total('changed'))

        print(
            arm,
            'calls',total('bf_calls'),
            'swaps',total('changed'),
            'early/low/digit %',
            *[round(100*total(k)/n,1)
              for k in ['early','low','digit']],
            'mean gap',round(total('gap')/n,4),
            'NFE',total('nfe')
        )

    print(
        'Unused calls',sum(a['unused'] for a in g),
        'R beyond schedule',sum(a['extra']>0 for a in g)
    )

    by=defaultdict(int)
    for a in g:
        by[a['id']]+=a['delta']

    hist=Counter({0:1})
    for t in by.values():
        if t:
            nxt=Counter()
            for v,n in hist.items():
                nxt[v+t]+=n
                nxt[v-t]+=n
            hist=nxt

    print(
        'Paired sign-flip p by ID',
        round(sum(
            n for v,n in hist.items()
            if abs(v)>=abs(sum(by.values()))
        )/sum(hist.values()),5)
    )

print('\nDisagreements')

for a in rows:
    if a['delta']:
        print(
            a['key'],
            'winner','R' if a['delta']>0 else 'S',
            'control',a['control'],
            'answers S/R',a['Spred'],a['Rpred'],
            'length',a['Slen'],a['Rlen'],
            'calls',a['Sbf_calls'],a['Rbf_calls'],
            'first',a['first'],
            'hidden',a['hidden'],
            'top',a['top']
        )

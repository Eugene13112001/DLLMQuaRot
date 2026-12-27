import csv,json,gzip,hashlib,zipfile
from pathlib import Path
from collections import defaultdict

D=Path(__file__).resolve().parent
H=Path('dream_h16_recent32_v1')
R=Path('dream_aime90_bf_rank_k4v4_v1')

ids=[60,61,2005,2006,2035,2036]
methods=['qumix_k4v4','dllm_kvq_k4v4']
rows=[]
manifest=[]
groups=[]

def save(name,data):
    with (D/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

def band(x,cuts):
    for j,c in enumerate(cuts):
        if x<=c:
            return f'({cuts[j-1]},{c}]' if j else f'<={c}'
    return f'>{cuts[-1]}'

for m in methods:
    for i in ids:
        f=H/f'{i}_{m}.json'
        t=R/f'{i}_{m}_bf_rank.jsonl.gz'
        data=json.loads(f.read_bytes())

        assert (data['id'],data['mode'])==(i,m)

        for path in (f,t):
            manifest.append(dict(
                path=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            ))

        events={(e['block'],e['step']):e for e in data['events']}
        assert len(events)==len(data['events'])

        prev={}
        last=None

        with gzip.open(t) as z:
            for n,line in enumerate(z,1):
                b,s,q,_,ch,h,tok,p,bt,bp=json.loads(line)

                if b!=last:
                    prev={}

                if (b,s) in events:
                    e=events.pop((b,s))

                    assert [q[0],ch[0],h,tok,p,bt,bp]==[
                        e[k] for k in (
                            'q','ref','hidden','tokens','probs',
                            'ref_tokens','ref_probs'
                        )
                    ]

                    a=h.index(q[0])
                    j=h.index(e['local'])
                    r=h.index(ch[0])

                    v=e['local_probs']
                    u=e['local_tokens']

                    order=sorted(
                        range(len(h)),
                        key=lambda k:(-p[k],k!=a,h[k])
                    )

                    runner=order[1]
                    gap=p[a]-p[runner]

                    assert order[0]==a and gap<=.02 and p[a]<=.6
                    assert len(q)==len(ch)==1 and b>=32

                    for pr,k in [(v,j),(bp,r)]:
                        assert k==min(
                            order,key=lambda x:(-pr[x],x!=a,h[x])
                        )

                    delta=int(j==r)-int(a==r)

                    action=(
                        'fixed' if delta>0 else
                        'spoiled' if delta<0 else
                        'other' if a!=j else 'stay'
                    )

                    hist='first'
                    change=''

                    if h[a] in prev and h[runner] in prev:
                        hist=str(sum(
                            prev[h[k]][0]!=tok[k]
                            for k in (a,runner)
                        ))
                        change=p[a]-prev[h[a]][1]

                    margin=v[j]-max(v[k] for k in order if k!=j)

                    rows.append(dict(
                        method=m,
                        id=i,
                        block=b,
                        step=s,
                        hidden=len(h),
                        q=h[a],
                        second=h[runner],
                        local=h[j],
                        ref=h[r],
                        top=p[a],
                        gap=gap,
                        distance=abs(h[a]-h[runner]),
                        previous_changes=hist,
                        leader_jump=change,
                        q_token=tok[a],
                        second_token=tok[runner],
                        promoted_token=tok[j],
                        local_rank=order.index(j)+1,
                        local_margin=margin,
                        local_gain=v[j]-v[a],
                        same_tokens=int(
                            tok[a]==u[a] and tok[j]==u[j]
                        ),
                        before=int(a==r),
                        after=int(j==r),
                        action=action,
                        net=delta
                    ))

                prev=dict(zip(h,zip(tok,p)))
                last=b

        assert not events and n==data['passes']
        print('Verified',i,m,len(data['events']))

save('events.csv',rows)
save('manifest.csv',manifest)

def report(m,feature,value,g):
    if not g:return

    f=sum(x['net']==1 for x in g)
    s=sum(x['net']==-1 for x in g)
    o=sum(x['action']=='other' for x in g)

    by=defaultdict(int)
    for x in g:
        by[x['id']]+=x['net']

    net=f-s
    loo=[net-by.get(i,0) for i in ids]

    w=sum(v>0 for v in by.values())
    l=sum(v<0 for v in by.values())
    N=len(g)

    groups.append(dict(
        method=m,feature=feature,value=value,
        n=N,ids=len(by),
        fixed=f,spoiled=s,other=o,stay=N-f-s-o,
        net=net,
        delta_pp=100*net/N,
        positive_ids=w,negative_ids=l,
        net_without61=net-by.get(61,0),
        loo_min=min(loo),loo_max=max(loo),
        by_id=json.dumps(dict(by),sort_keys=True)
    ))

    print(
        f'{feature+" "+str(value):26} '
        f'{N:4} {f:3} {s:3} {o:3} '
        f'{net:+4} {100*net/N:+6.1f} '
        f'{w}/{l} [{min(loo):+d},{max(loo):+d}]'
    )

for m in methods:
    g=[x for x in rows if x['method']==m]

    print('\n'+'='*78)
    print(m)
    print('='*78)
    print('Feature                      N   F   S   O  Net   pp   +/-ID  LOO')

    report(m,'all','',g)
    report(m,'without','61',[x for x in g if x['id']!=61])

    for i in ids:
        report(m,'ID',i,[x for x in g if x['id']==i])

    print('\n=== BEFORE LOCAL PASS ===')

    features={
        'gap':lambda x:band(x['gap'],[0,.005,.01]),
        'top':lambda x:band(x['top'],[.3,.4,.5]),
        'hidden':lambda x:band(x['hidden'],[4,8,16]),
        'step':lambda x:band(x['step'],[4,8,16]),
        'distance':lambda x:band(x['distance'],[1,4,8]),
        'block_start':lambda x:band(
            x['block'],[1023,4095,8191]
        ),
        'token_changes':lambda x:x['previous_changes'],
        'leader_jump':lambda x:band(
            x['leader_jump'],[-.05,.05]
        ) if x['leader_jump']!='' else 'first',
        'same_Q_token':lambda x:int(
            x['q_token']==x['second_token']
        )
    }

    for k,fn in features.items():
        bins=defaultdict(list)
        for x in g:
            bins[fn(x)].append(x)
        for v,a in bins.items():
            report(m,k,v,a)

    print('\n=== AFTER LOCAL PASS, CHANGED POSITIONS ONLY ===')

    changed=[x for x in g if x['q']!=x['local']]

    for k,cuts in [
        ('local_rank',[2,3]),
        ('local_margin',[.005,.01,.02]),
        ('local_gain',[.005,.01,.02]),
        ('same_tokens',[0])
    ]:
        bins=defaultdict(list)
        for x in changed:
            bins[band(x[k],cuts)].append(x)
        for v,a in bins.items():
            report(m,k,v,a)

    print('\n=== ACCEPTANCE THRESHOLDS ===')

    for threshold in [0,.005,.01,.02]:
        a=[x for x in changed if x['local_margin']>=threshold]
        report(m,'accept_margin>=',threshold,a)

    first=groups[next(
        k for k,x in enumerate(groups) if x['method']==m
    )]

    assert (
        first['n'],first['fixed'],first['spoiled'],first['other']
    )==(
        (285,46,36,17) if m==methods[0]
        else (257,44,40,4)
    )

save('groups.csv',groups)

print('\nVerified',len(rows),'events.')
print('F=fixed S=spoiled O=other')
print('LOO = range of net after excluding one ID')

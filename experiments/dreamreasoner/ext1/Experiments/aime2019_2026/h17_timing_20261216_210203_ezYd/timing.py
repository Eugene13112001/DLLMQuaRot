import csv,json,gzip,hashlib
from pathlib import Path
from itertools import zip_longest

O=Path(__file__).resolve().parent
H=Path('dream_h17_recent32_margin01_v1')
B=Path('dream_aime89_native_bf16_arithmetic_v1')
C=Path('dream_aime90_bf_rank_k4v4_v1')
M=['qumix_k4v4','dllm_kvq_k4v4']

files=sorted(p for m in M for p in H.glob('[0-9]*_'+m+'.json'))
rows=[]
events=[]
errors=[]

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name,data):
    if data:
        with (O/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0])
            w.writeheader()
            w.writerows(data)

def analyse(f):
    x=read(f)
    i=x['id']
    m=x['mode']
    tr=f.with_suffix('.jsonl.gz')
    cf=C/f'{i}_{m}_control.json'
    c=read(cf)
    bf=read(B/f'{i}_bf16_control.json')

    assert f.stem==f'{i}_{m}'
    assert c['id']==bf['id']==i and c['mode']==m
    assert c['correct']==x['control']
    assert bf['correct']==x['bf16']
    assert sha(tr)==x['trace_sha']

    a=c['token_ids']
    b=x['token_ids']
    assert len(a)==x['control_length']
    assert len(b)==x['length']

    diff=next((k for k,(u,v) in enumerate(zip_longest(a,b))
               if u!=v),None)

    group=('fixed' if x['correct'] else 'spoiled') \
        if x['correct']!=x['control'] \
        else ('kept' if x['correct'] else 'wrong')

    e=[]
    seen={}
    checks=[0,0]
    passes=[0,0]

    with gzip.open(tr,'rt') as s:
        for n,line in enumerate(s,1):
            t=json.loads(line)
            off=t['block']
            late=int(off>=4096)
            passes[late]+=1
            checks[late]+=int('local' in t)
            ids=dict(zip(t['hidden'],t['tokens']))

            if t['q']!=t['chosen']:
                u,=t['q']
                v,=t['chosen']
                assert v==t['local'] and t['margin']>=.01

                e.append(dict(
                    id=i,method=m,outcome=group,
                    block=off,step=t['step'],pass_no=n,
                    late=late,cross=int(off<4096<=off+31),
                    defer=off+u,promote=off+v,
                    candidate=ids[u],promoted_token=ids[v],
                    margin=t['margin']
                ))

            for v in t['chosen']:
                assert off+v not in seen
                seen[off+v]=(ids[v],n)

    assert sum(passes)==x['passes']
    assert sum(checks)==x['checks']
    assert len(e)==x['changed']
    assert all(seen[k][0]==v for k,v in enumerate(b))

    for z in e:
        k=z['defer']
        valid=k<len(b)
        z.update(
            final=b[k] if valid else None,
            changed=int(b[k]!=z['candidate']) if valid else None,
            wait=seen[k][1]-z['pass_no'] if k in seen else None
        )

    r=dict(
        id=i,method=m,outcome=group,
        bf_len=len(bf['token_ids']),
        control_len=len(a),h17_len=len(b),
        first_diff=diff,
        first_swap=e[0]['block'] if e else None,
        first_change=next(
            (z['block'] for z in e if z['changed']),None),
        trace_sha=x['trace_sha'],
        result_sha=sha(f),control_sha=sha(cf)
    )

    for j in (0,1):
        g=[z for z in e if z['late']==j]
        r.update({
            k+str(j):v for k,v in dict(
                passes=passes[j],
                checks=checks[j],
                swaps=len(g),
                changed=sum(z['changed']==1 for z in g),
                unscored=sum(z['changed'] is None for z in g)
            ).items()
        })

    rows.append(r)
    events.extend(e)

print('Snapshot',len(files),'/166')

for k,f in enumerate(files,1):
    try:
        analyse(f)
    except Exception as ex:
        errors.append(dict(file=f.name,error=repr(ex)))
        print('ERROR',f.name,repr(ex))
    if k%20==0:
        print('Checked',k)

save('per_id.csv',rows)
save('swaps.csv',events)
save('errors.csv',errors)

for m in M:
    print('\n'+'='*65)
    print(m)
    print('='*65)

    for group in ('fixed','spoiled','kept','wrong'):
        g=sorted([r for r in rows
                  if r['method']==m and r['outcome']==group],
                 key=lambda r:r['id'])
        if not g:
            continue

        print('\n',group,'n',len(g),
              'reached late',sum(r['passes1']>0 for r in g))

        for key in ('first_swap','first_change','first_diff'):
            z=[r[key] for r in g if r[key] is not None]
            print(key,'early/late/none',
                  sum(v<4096 for v in z),
                  sum(v>=4096 for v in z),len(g)-len(z))

        for j in '01':
            def total(key):
                return sum(r[key+j] for r in g)

            print('before' if j=='0' else 'after',
                  'swaps/checks',total('swaps'),'/',total('checks'),
                  'changed/scored',total('changed'),'/',
                  total('swaps')-total('unscored'),
                  'swaps/1K passes',
                  round(1000*total('swaps')/total('passes'),2)
                  if total('passes') else '-')

        if group in ('fixed','spoiled'):
            print('ID BF_len Q_len H17_len swaps<4K >=4K '
                  'changed<4K >=4K first_swap first_change first_diff')
            for r in g:
                print(*(r[k] for k in
                    'id bf_len control_len h17_len swaps0 swaps1 '
                    'changed0 changed1 first_swap first_change first_diff'.split()))

print('\nVerified',len(rows),
      'errors',len(errors),
      'crossing swaps',sum(z['cross'] for z in events))

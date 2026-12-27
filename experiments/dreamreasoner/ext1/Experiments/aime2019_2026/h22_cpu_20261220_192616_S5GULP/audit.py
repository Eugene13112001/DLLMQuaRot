import csv,json,gzip,hashlib,shutil,subprocess,zipfile
from pathlib import Path
import numpy as np

O=Path(__file__).resolve().parent
A=Path('dream_h17_recent32_margin01_24576_v1')
D=Path('dream_omni30_k4v4_h17_h21_24576_v1')
V=Path('omni_math_cpu_v1/run_20261220_082447_ksOEgB/venv/bin/python')

M=['qumix_k4v4','dllm_kvq_k4v4']
I=[i for i in [*range(60,90),*range(2005,2065)]
   if i not in (60,61,62,2005,2006,2035,2036)]
F=['1074','1364','2234','2592','2656']

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(p,L):
    with (O/p).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(
            f,fieldnames=list(dict.fromkeys(k for r in L for k in r))
        )
        w.writeheader()
        w.writerows(L)

print('H22 CPU ONLY')
print('AIME',len(I),'IDs x 2')
print('Omni-MATH',F)

S=O/'omni'
S.mkdir(exist_ok=True)

for name in [
    'grade.py','plan.json','protocol.json',
    'h21_frozen.json','h21_routes.csv','progress.csv'
]:
    shutil.copyfile(D/name,S/name)

plan=read(S/'plan.json')
arms=['bf16']+[m+'_'+a for m in M for a in ('control','h17')]

for i in F:
    for arm in arms:
        for suf in ['.json','.jsonl.gz']:
            p=D/(i+'_'+arm+suf)
            shutil.copyfile(p,S/p.name)

save('omni/progress.csv',[
    r for r in rows(S/'progress.csv') if r['id'] in F
])

save('omni/h21_routes.csv',[
    r for r in rows(S/'h21_routes.csv') if r['id'] in F
])

subprocess.run(
    [str(V),'-I',str(S/'grade.py'),'all'],
    check=True
)

G={(r['id'],r['arm']):r for r in rows(S/'per_id.csv')}
assert len(G)==35

tok=None
try:
    from tokenizers import Tokenizer
    cfg=read(S/'protocol.json')
    f=Path(cfg['model'])/'tokenizer.json'
    if not f.exists():
        from huggingface_hub import hf_hub_download
        f=hf_hub_download(
            cfg['model'],
            'tokenizer.json',
            revision=cfg['revision'],
            local_files_only=True
        )
    tok=Tokenizer.from_file(str(f))
    print('Tokenizer OK',f)
except Exception as e:
    print('Token IDs only',e)

def dec(t):
    return tok.decode(t,skip_special_tokens=False) if tok else str(t)

B=[]
events=[]
manifest=[]
cases=[]

def scan(p,detail=False):
    d=read(p)
    t=d['token_ids']
    L=len(t)
    tr=p.with_suffix('.jsonl.gz')

    assert sha(tr)==d['trace_sha'] and L==d['length']<=24576,p

    manifest.append(dict(
        file=str(p),
        json_sha=sha(p),
        trace_sha=d['trace_sha']
    ))

    seen={}
    hist=[]
    sw=[]
    checks=0
    proposed=0
    pending={}

    with gzip.open(tr,'rt') as f:
        for j,line in enumerate(f,1):
            x=json.loads(line)

            b,h,q,k,u,pr=[
                x[z] for z in (
                    'block','hidden','q','chosen','tokens','probs'
                )
            ]

            n=len(seen)

            assert len(q)==len(k)>0 and set(q+k)<=set(h)

            if detail:
                hist.append(x)

            if 'local' in x:
                checks+=1
                proposed+=int(x['local']!=q[0])
                assert (k!=q)==(
                    x['local']!=q[0] and x['margin']>=.01
                )

            if k!=q:
                a=b+q[0]
                z=b+k[0]
                v=u[h.index(q[0])]
                top,second=sorted(pr,reverse=True)[:2]

                e=dict(
                    file=p.stem,
                    pass_no=j,
                    before=n,
                    block=b,
                    step=x['step'],
                    defer=a,
                    promote=z,
                    top=top,
                    gap=top-second,
                    margin=x['margin'],
                    distance=abs(a-z),
                    candidate=v,
                    promoted=u[h.index(k[0])],
                    final=None,
                    wait=None,
                    changed_token=None
                )

                pending.setdefault(a,[]).append(e)
                sw.append(e)
                events.append(e)

            for pos in k:
                a=b+pos
                v=u[h.index(pos)]

                assert a>=0 and a not in seen
                seen[a]=v

                for e in pending.pop(a,[]):
                    e.update(
                        final=v,
                        wait=j-e['pass_no'],
                        changed_token=int(e['candidate']!=v)
                    )

                    if detail:
                        e.update(
                            old_text=dec([e['candidate']]),
                            new_text=dec([v]),
                            context=dec(t[max(0,a-20):a+21])
                        )

    assert all(
        seen.get(a)==v for a,v in enumerate(t)
    ),p

    assert (j,len(sw),checks,proposed)==(
        d['passes'],d['changed'],d['checks'],d['proposed']
    ),p

    def avg(field):
        vals=[e[field] for e in sw if e[field]!=None]
        return float(np.mean(vals)) if vals else None

    r=dict(
        id=d['id'],
        mode=d.get('mode',d.get('arm')),
        length=L,
        nfe=d['nfe'],
        checks=checks,
        proposed=proposed,
        swaps=len(sw),
        rate=1000*len(sw)/max(1,L),
        acceptance=len(sw)/max(1,checks),
        first=sw[0]['before'] if sw else None,
        near=sum(e['distance']==1 for e in sw),
        revised=avg('changed_token'),
        top=avg('top'),
        gap=avg('gap'),
        margin=avg('margin'),
        distance=avg('distance'),
        wait=avg('wait'),
        cap=int(L==24576),
        cycle=d.get('cycle')
    )

    for w in [128,256,512,1024,4096]:
        r['s'+str(w)]=sum(e['before']<w for e in sw)

    return r,hist,t

def diff(a,b):
    return next(
        (j for j,(x,y) in enumerate(zip(a,b)) if x!=y),
        min(len(a),len(b)) if len(a)!=len(b) else -1
    )

print('\n'+'='*70)
print('OMNI-MATH FULL TRACE ANALYSIS')
print('='*70)

for i in F:
    print('\nOMNI',i,'gold',plan[i]['gold'])
    data={}

    for arm in arms:
        p=S/f'{i}_{arm}.json'
        data[arm]=scan(p,True)
        B.append(data[arm][0])
        (S/(p.stem+'.txt')).write_text(read(p)['raw_text'])

    for m in M:
        c=m+'_control'
        h=m+'_h17'
        g=m+'_h21_offline'

        rc,X,tc=data[c]
        rh,Y,th=data[h]

        first=diff(
            [(x['block'],x['chosen']) for x in X],
            [(x['block'],x['chosen']) for x in Y]
        )

        a=diff(tc,th)
        same=0

        if 0<=first<min(len(X),len(Y)):
            same=int(all(
                X[first][z]==Y[first][z]
                for z in [
                    'block','step','hidden','q','tokens','probs'
                ]
            ))

            (S/f'{i}_{m}_split.json').write_text(
                json.dumps(dict(
                    control=X[first:first+3],
                    h17=Y[first:first+3]
                ),indent=1)
            )

        r=dict(
            id=i,
            mode=m,
            gold=plan[i]['gold'],
            route=G[i,g]['selected'],
            first_pass=first+1 if first>=0 else None,
            same_inputs=same,
            first_token=a,
            control_length=len(tc),
            h17_length=len(th),
            swaps=rh['swaps'],
            rate=rh['rate'],
            s512=rh['s512'],
            checks=rh['checks']
        )

        for key,arm in [
            ('bf','bf16'),('control',c),('h17',h),('h21',g)
        ]:
            for field in ['answer','correct','grade_status']:
                r[key+'_'+field]=G[i,arm][field]

        if a>=0:
            r['context_C']=dec(tc[max(0,a-32):a+64])
            r['context_H']=dec(th[max(0,a-32):a+64])

        cases.append(r)

        print(
            m,'C/H17/H21',
            *[G[i,z]['answer'] or '?' for z in (c,h,g)],
            'len',len(tc),len(th),
            'swaps',rh['swaps'],
            '/1K',round(rh['rate'],2),
            'first512',rh['s512'],
            'same',same,
            'diff',a
        )

        if a>=0:
            print('  Control:',repr(r['context_C'])[:350])
            print('  H17:    ',repr(r['context_H'])[:350])

save('cases.csv',cases)
save('omni_metrics.csv',B)
B.clear()

print('\n'+'='*70)
print('AIME FULL H17 ANALYSIS')
print('='*70)

for m in M:
    for i in I:
        p=A/f'{i}_{m}.json'
        d=read(p)

        assert (d['id'],d['mode'],d['budget'])==(i,m,24576)

        r,_,_=scan(p)

        c=int(d['control'])
        h=int(d['correct'])

        r.update(
            C=c,
            H=h,
            BF=int(d['bf16']),
            base_len16=d['control_length_16k'],
            group=['wrong','fixed','spoiled','right'][2*c+h]
        )

        B.append(r)

        if r['C']!=r['H']:
            print(
                'AIME',m,i,r['group'],
                'rate %.2f'%r['rate'],
                'first512',r['s512']
            )

        if len(B)%20==0:
            print('Verified',len(B),'/166')

assert len(B)==166

save('aime.csv',B)
save('manifest.csv',manifest)
save('swaps.csv',events)

print('Verified 166 AIME + 25 Omni traces')

rng=np.random.default_rng(20261220)
tests=[]

for m in M:
    a=[r for r in B if r['mode']==m]

    print('\n'+'='*65)
    print(m,'C/H17',sum(r['C'] for r in a),sum(r['H'] for r in a))
    print('='*65)

    for group in ['fixed','wrong','spoiled','right']:
        z=[r for r in a if r['group']==group]

        print('\n',group,'n=',len(z))

        for k in [
            'length','swaps','rate','checks','acceptance',
            's128','s256','s512','s1024','s4096',
            'first','top','gap','margin',
            'distance','wait','revised','near'
        ]:
            vals=[r[k] for r in z if r[k] is not None]
            if vals:
                print(
                    f'  {k:14s}',
                    f'mean={np.mean(vals):.4f}',
                    f'median={np.median(vals):.4f}'
                )

    for c in [1,0]:
        for key in ['s512','rate']:
            z=[
                r for r in a
                if r['C']==c
                and (key!='s512' or r['length']>=512)
            ]

            y=np.array([r['H']!=c for r in z])
            v=np.array([r[key] for r in z],float)

            assert 0<y.sum()<len(y)

            obs=v[y].mean()-v[~y].mean()
            null=np.zeros(20000)

            strata=np.array([
                2*r['BF']+int(r['base_len16']>=4096)
                for r in z
            ])

            for s in np.unique(strata):
                u=v[strata==s]
                k=int(y[strata==s].sum())

                idx=np.argsort(
                    rng.random((len(null),len(u))),axis=1
                )[:,:k]

                null+=u[idx].sum(1)-k*u.mean()

            score=sum(
                (v[strata==s]-v[strata==s].mean())[
                    y[strata==s]
                ].sum()
                for s in np.unique(strata)
            )

            p=(1+sum(
                abs(null)>=abs(score)-1e-9
            ))/(len(null)+1)

            tests.append(dict(
                mode=m,
                contrast='spoiled-right' if c else 'fixed-wrong',
                metric=key,
                n=len(z),
                flips=int(y.sum()),
                delta_raw=obs,
                score=score,
                p=p
            ))

print('\n'+'='*70)
print('STATISTICAL TESTS | 20000 permutations | Holm')
print('='*70)

last=0

for j,r in enumerate(sorted(tests,key=lambda x:x['p'])):
    last=max(last,min(1,(len(tests)-j)*r['p']))
    r['holm']=last

    print(
        r['mode'],r['contrast'],r['metric'],
        'delta %.3f p %.5f Holm %.5f'%(
            r['delta_raw'],r['p'],last
        )
    )

save('tests.csv',tests)

print('\nCOMPLETE H22 CPU')
print('Total swap events',len(events))
print('Results',O)

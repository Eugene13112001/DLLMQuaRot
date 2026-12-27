import csv,json,math,hashlib
import numpy as np
from pathlib import Path
from datetime import datetime,timezone

O=Path(__file__).resolve().parent
rng=np.random.default_rng(20261218)
B=50000

# BF16 length >=4096, from archived AIME controls.
# Extending capped generations cannot change membership.
LONG={
63,64,70,73,74,76,77,78,80,81,82,85,88,
2009,2011,2012,2013,2014,2015,2016,2017,
2018,2019,2022,2024,2027,2030,2032,2033,
2034,2043,2044,2045,2046,2048,2049,2051,
2052,2057,2058,2059,2060,2061,2062,2063,2064
}

IDS=set(range(60,90))|set(range(2005,2065))
IDS-={60,61,62,2005,2006,2035,2036}
assert len(IDS)==83 and len(LONG)==46 and LONG<=IDS

MODES=['qumix_k4v4','dllm_kvq_k4v4']
ARMS=['K4V4','H17','H19A','H19B']

def read(name):
    with (O/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    if not rows:return
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def bit(x):
    x=str(x).strip().lower()
    if x in ('1','true','1.0'):return 1
    if x in ('0','false','0.0'):return 0
    raise ValueError(f'Unexpected boolean {x!r}')

def exact(w,l):
    n=w+l
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k)
        for k in range(min(w,l)+1))/2**n)

def ci(x):
    x=np.asarray(x,dtype=float)
    n=len(x)
    if not n:return float('nan'),float('nan')
    vals=[]
    for j in range(0,B,2000):
        idx=rng.integers(0,n,size=(min(2000,B-j),n))
        vals.append(x[idx].mean(axis=1))
    return np.percentile(np.concatenate(vals)*100,[2.5,97.5])

def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['p'])
    z=0.
    for j,i in enumerate(order):
        z=max(z,min(1.,(len(order)-j)*rows[i]['p']))
        rows[i]['holm']=z

r17=read('source_h17.csv')
r19=read('source_h19.csv')

print(datetime.now(timezone.utc))
print('H17 rows:',len(r17),'/166')
print('H19 rows:',len(r19),'/332')
print('BF16 short:',len(IDS-LONG),'long:',len(LONG))
print('Bootstrap:',B)

a={}
b={}
for x in r17:
    key=(int(x['id']),x['mode'])
    assert key not in a,key
    assert int(x['budget'])==24576,key
    assert key[0] in IDS and key[1] in MODES
    a[key]=x

for x in r19:
    key=(int(x['id']),x['mode'],x['arm'])
    assert key not in b,key
    assert int(x['cap'])==24576,key
    assert key[0] in IDS and key[1] in MODES
    assert key[2] in ('A','B')
    b[key]=x

paired=[]
missing=[]
for m in MODES:
    for i in sorted(IDS):
        h=a.get((i,m))
        u=b.get((i,m,'A'))
        v=b.get((i,m,'B'))
        group='long' if i in LONG else 'short'
        if h is None or u is None or v is None:
            missing.append(dict(id=i,mode=m,group=group,
                missing_H17=int(h is None),
                missing_A=int(u is None),
                missing_B=int(v is None)))
            continue

        c=bit(h['control'])
        assert c==bit(u['control'])==bit(v['control']),(i,m)
        assert bit(h['control_16k'])==bit(u['control16'])==bit(v['control16']),(i,m)
        assert h['control_file_16k']==u['control_file']==v['control_file'],(i,m)
        for x in (h,u,v):
            assert 0<int(x['length'])<=24576

        paired.append(dict(
            id=i,mode=m,group=group,
            BF16=bit(h['bf16']),
            K4V4=c,
            H17=bit(h['correct']),
            H19A=bit(u['correct']),
            H19B=bit(v['correct']),
            H17_answer=h['pred'],
            H19A_answer=u['pred'],
            H19B_answer=v['pred'],
            H17_length=int(h['length']),
            H19A_length=int(u['length']),
            H19B_length=int(v['length']),
            H17_swaps=int(h['changed']),
            H19A_token_changes=int(u['token_changes']),
            H19B_token_changes=int(v['token_changes']),
            H19B_swaps=int(v['changed']),
            H17_checks=int(h['checks']),
            H19A_checks=int(u['checks']),
            H19B_checks=int(v['checks']),
            H17_nfe=int(h['nfe'])+int(h['checks']),
            H19A_nfe=int(u['nfe'])+int(u['checks']),
            H19B_nfe=int(v['nfe'])+int(v['checks']),
            H17_cycle=int(h['cycle'])>0,
            H19A_cycle=int(u['cycle'])>0,
            H19B_cycle=int(v['cycle'])>0,
            H17_trace=h['trace'],
            H19A_trace=u['trace'],
            H19B_trace=v['trace']
        ))

save('per_id.csv',paired)
save('missing.csv',missing)

summaries=[]
tests=[]
effects=[]
patterns=[]
groups4=[]
length_effects=[]

def arr(g,k):
    return np.array([x[k] for x in g],dtype=float)

def compare(g,m,group,left,right):
    d=arr(g,left)-arr(g,right)
    wins=[x['id'] for x in g if x[left]>x[right]]
    losses=[x['id'] for x in g if x[left]<x[right]]
    lo,hi=ci(d)
    row=dict(mode=m,group=group,
        comparison=left+' vs '+right,n=len(g),
        wins=len(wins),losses=len(losses),
        ties=len(g)-len(wins)-len(losses),
        delta_pp=100*d.mean(),ci_low=lo,ci_high=hi,
        p=exact(len(wins),len(losses)),
        holm=None,win_ids=json.dumps(wins),
        loss_ids=json.dumps(losses))
    tests.append(row)
    return row

def effect(m,group,name,d):
    lo,hi=ci(d)
    effects.append(dict(mode=m,group=group,
        effect=name,n=len(d),delta_pp=100*d.mean(),
        ci_low=lo,ci_high=hi))
    print(f'  {name:27s} {100*d.mean():+7.2f} pp'
          f'  95% CI [{lo:+.2f}, {hi:+.2f}]')

for m in MODES:
    data=[x for x in paired if x['mode']==m]
    print('\n'+'='*76)
    print(m,'| complete',len(data),'/83')
    print('='*76)

    for group in ('all','short','long'):
        g=[x for x in data if group=='all' or x['group']==group]
        if not g:continue
        n=len(g)
        print('\n'+'-'*76)
        print({'all':'ALL',
               'short':'SHORT BF16 <4096',
               'long':'LONG BF16 >=4096'}[group],
              f'| n={n}')
        print('-'*76)
        print('IDs:',[x['id'] for x in g])
        print(f'{"Method":10s} {"Correct":10s} {"Accuracy":10s}'
              f' {"Delta pp":10s} {"Fixed":7s} {"Spoiled":7s}')

        for arm in ['BF16']+ARMS:
            correct=sum(x[arm] for x in g)
            fixed=[x['id'] for x in g if x[arm]>x['K4V4']]
            spoiled=[x['id'] for x in g if x[arm]<x['K4V4']]
            delta=100*(len(fixed)-len(spoiled))/n

            summaries.append(dict(
                mode=m,group=group,arm=arm,n=n,
                correct=correct,accuracy=100*correct/n,
                delta_pp=delta,fixed=len(fixed),
                spoiled=len(spoiled),
                fixed_ids=json.dumps(fixed),
                spoiled_ids=json.dumps(spoiled)))

            print(f'{arm:10s} {correct:3d}/{n:<6d}'
                  f' {100*correct/n:8.2f}%'
                  f' {delta:+9.2f} {len(fixed):7d}'
                  f' {len(spoiled):7d}')

        print('\nPaired comparisons | exact McNemar')
        for left,right in [
            ('H17','K4V4'),
            ('H19A','K4V4'),
            ('H19B','K4V4'),
            ('H19B','H19A'),
            ('H19B','H17'),
            ('H17','H19A')]:
            t=compare(g,m,group,left,right)
            print(f"{t['comparison']:18s} "
                  f"W/L={t['wins']}/{t['losses']} "
                  f"delta={t['delta_pp']:+.2f} pp "
                  f"CI [{t['ci_low']:+.2f}, {t['ci_high']:+.2f}] "
                  f"p={t['p']:.5f}")
            if left=='H17' and right=='K4V4' or (
                left=='H19B' and right=='H19A'):
                print('  Wins:',t['win_ids'])
                print('  Loss:',t['loss_ids'])

        c=arr(g,'K4V4')
        h=arr(g,'H17')
        u=arr(g,'H19A')
        v=arr(g,'H19B')

        print('\nFactorial effects')
        effect(m,group,'Order only: H17-C',h-c)
        effect(m,group,'Token only: A-C',u-c)
        effect(m,group,'Order added: B-A',v-u)
        effect(m,group,'Token added: B-H17',v-h)
        effect(m,group,'Order average',((h-c)+(v-u))/2)
        effect(m,group,'Token average',((u-c)+(v-h))/2)
        effect(m,group,'Interaction: B-A-H17+C',v-u-h+c)

        print('\nFour baseline groups')
        for bf,q,label in [
            (1,1,'Both correct'),
            (1,0,'Lost BF16'),
            (0,1,'Only K4V4 correct'),
            (0,0,'Both wrong')]:
            z=[x for x in g if x['BF16']==bf and x['K4V4']==q]
            counts={k:sum(x[k] for x in z) for k in ARMS}
            groups4.append(dict(mode=m,group=group,
                baseline=label,n=len(z),**counts))
            print(f'{label:20s} n={len(z):3d} '
                  f"C/H17/A/B={counts['K4V4']}/"
                  f"{counts['H17']}/{counts['H19A']}/"
                  f"{counts['H19B']}")

        print('\nGeneration diagnostics')
        for arm in ['H17','H19A','H19B']:
            lens=arr(g,arm+'_length')
            nfes=arr(g,arm+'_nfe')
            print(f'{arm:8s} mean length={lens.mean():.0f}'
                  f' mean NFE+checks={nfes.mean():.0f}'
                  f' cap24={int((lens==24576).sum())}'
                  f' cycles={int(arr(g,arm+"_cycle").sum())}')

        if group!='all':
            conditions=[
                ('Only order fixes',
                 lambda x:not x['K4V4'] and x['H17'] and not x['H19A']),
                ('Only token fixes',
                 lambda x:not x['K4V4'] and x['H19A'] and not x['H17']),
                ('Both separately fix',
                 lambda x:not x['K4V4'] and x['H17'] and x['H19A']),
                ('Only combination fixes',
                 lambda x:not x['K4V4'] and not x['H17'] and not x['H19A'] and x['H19B']),
                ('Order spoils',
                 lambda x:x['K4V4'] and not x['H17']),
                ('Token spoils',
                 lambda x:x['K4V4'] and not x['H19A']),
                ('Adding order helps',
                 lambda x:not x['H19A'] and x['H19B']),
                ('Adding order hurts',
                 lambda x:x['H19A'] and not x['H19B'])]
            print('\nMechanism patterns')
            for label,fn in conditions:
                ids=[x['id'] for x in g if fn(x)]
                print(f'{label:26s} {len(ids):3d} {ids}')
                patterns.append(dict(mode=m,group=group,
                    pattern=label,n=len(ids),ids=json.dumps(ids)))

    short=[x for x in data if x['group']=='short']
    long=[x for x in data if x['group']=='long']

    if short and long:
        print('\n=== LENGTH DEPENDENCE ===')
        contrasts=[
            ('H17 vs control','H17','K4V4'),
            ('H19A vs control','H19A','K4V4'),
            ('H19B vs control','H19B','K4V4'),
            ('Order on top of A','H19B','H19A')]
        for label,l,r in contrasts:
            ds=arr(short,l)-arr(short,r)
            dl=arr(long,l)-arr(long,r)
            observed=dl.mean()-ds.mean()
            boot=[]
            for j in range(0,B,2000):
                size=min(2000,B-j)
                xl=dl[rng.integers(0,len(dl),(size,len(dl)))].mean(axis=1)
                xs=ds[rng.integers(0,len(ds),(size,len(ds)))].mean(axis=1)
                boot.append(xl-xs)
            lo,hi=np.percentile(np.concatenate(boot)*100,[2.5,97.5])
            print(f'{label:21s} short={100*ds.mean():+.2f}'
                  f' long={100*dl.mean():+.2f}'
                  f' difference={100*observed:+.2f} pp'
                  f' CI [{lo:+.2f}, {hi:+.2f}]')
            length_effects.append(dict(mode=m,
                comparison=label,n_short=len(ds),n_long=len(dl),
                short_pp=100*ds.mean(),long_pp=100*dl.mean(),
                difference_pp=100*observed,ci_low=lo,ci_high=hi))

holm(tests)

print('\n'+'='*76)
print('Multiple comparisons | Holm correction across all paired tests')
for t in tests:
    if t['p']<.10:
        print(t['mode'],t['group'],t['comparison'],
              f"p={t['p']:.6f} Holm={t['holm']:.6f}")

print('\n=== COMPLETENESS ===')
for m in MODES:
    g=[x for x in paired if x['mode']==m]
    print(m,'complete',len(g),'/83',
          'short',sum(x['group']=='short' for x in g),'/37',
          'long',sum(x['group']=='long' for x in g),'/46')
    print('Missing IDs:',[x['id'] for x in missing if x['mode']==m])

common=set.intersection(*[
    {x['id'] for x in paired if x['mode']==m}
    for m in MODES])

print('\n=== IDENTICAL IDs ACROSS BOTH QUANTIZERS ===')
for group in ('all','short','long'):
    for m in MODES:
        g=[x for x in paired if x['mode']==m
           and x['id'] in common
           and (group=='all' or x['group']==group)]
        if not g:continue
        print(m,group,'n=',len(g),
              'C/H17/A/B=',[sum(x[k] for x in g) for k in ARMS])

save('accuracy.csv',summaries)
save('paired_tests.csv',tests)
save('factorial_effects.csv',effects)
save('length_effects.csv',length_effects)
save('four_groups.csv',groups4)
save('mechanism_patterns.csv',patterns)

(O/'protocol.json').write_text(json.dumps(dict(
    budget=24576,
    split_BF16=4096,
    long_ids=sorted(LONG),
    eligible_ids=sorted(IDS),
    common_ids=sorted(common),
    bootstrap=B,
    seed=20261218,
    test='two-sided exact McNemar',
    correction='Holm across all paired comparisons',
    status='exploratory intermediate analysis',
    source_sha256={f:hashlib.sha256((O/f).read_bytes()).hexdigest()
        for f in ('source_h17.csv','source_h19.csv')}
),indent=2))

print('\nSaved:',O)
print('Intermediate analysis: incomplete runs may bias results.')

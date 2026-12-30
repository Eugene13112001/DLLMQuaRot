"""H146 deterministic allocation. All eligibility decisions depend on histories, never grades."""
from pathlib import Path
import numpy as np,pandas as pd,os,hashlib
D=Path(__file__).resolve().parent
os.chdir(D)
def save(x,k):pd.DataFrame(x).to_csv(k,index=False,float_format='%.10g',compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
a=pd.read_csv('inventory.csv')
t=pd.read_csv('archive20.csv').set_index(['uid','mode','arm'])
g=pd.read_csv('checks_a.csv.gz');h=pd.read_csv('checks_b.csv.gz')
gates={k:x.pre.to_numpy() for k,x in g.groupby('tag')}
sw={k:x.pre.to_numpy() for k,x in h[h.swap==1].groupby('key')}
empty=np.array([],int)
starts=dict(B=0,C=1024,D=4096,E=8192)
case=[];arms=[];requests=[];tests=[]
for r in a.itertuples():
 base={n:getattr(r,n) for n in ('job','uid','mode','bench','platform','cohort')}
 hasB=r.cohort=='main'
 cuts=sw.get(r.key,empty)
 first=cuts[0] if len(cuts) else np.inf
 cost=sum(cuts<4096) if hasB else None
 if hasB:assert len(cuts)==r.swaps
 has20=(r.uid,r.mode,'early') in t.index
 if has20:
    early=t.loc[r.uid,r.mode,'early'];late=t.loc[r.uid,r.mode,'late']
    assert early.reference_sha==r.B_sha and late.reference_sha==r.A_sha
    assert early.changed==cost and late.h17_changed==len(cuts) and early.h17_changed==len(cuts)
    assert early.h17==r.h17 and late.control==r.native
    if cost==0:assert late.changed==len(cuts)
    if cost==len(cuts):assert early.length==r.B_length
    if late.changed==0:assert late.length==r.A_length,(r.uid,r.mode)
    tests.append(dict(**base,early_swaps=cost,late_swaps=late.changed,extra=max(0,late.changed-cost),
          native=r.native,full=r.h17,early=early.correct,late=late.correct,cap_would_bind=int(late.changed>cost)))
 ga=gates.get(r.a_tag,empty)
 have_log=pd.notna(r.a_tag)
 # Unrelated alternative paths are never used as proof of absence of a gate.
 if have_log:assert len(ga)==r.gates
 same_hash=pd.isna(r.A_sha) or r.A_sha==r.sha256
 trusted=have_log and same_hash and r.src not in ['H82','H94']
 coverage=int(r.emitted) if trusted else 0
 complete=trusted and r.a_logged>=r.A_length and r.emitted>=r.A_length
 if trusted:assert (ga<coverage).all()
 def absent(s,e=np.inf):
    # Prefer observed gates. Allow a full block plus four special tokens for clipped lengths.
    if not complete and r.A_length+36<=s:return True
    if complete or coverage>=e:
        return not ((ga>=s)&(ga<e)).any()
    return False
 # A state encountered before the first B swap cannot have a different known H17 action.
 def alias(s):
    if hasB and first>=s:return 'B'
    if has20 and s==4096:return 'D20'
    if has20 and s>4096 and late.changed==0:return 'A'
    if absent(s):return 'A'
    return ''
 rec={}
 def setarm(arm,source,why,cnt=None,request='',dep='',extra=0):
    assert arm not in rec
    assert bool(source)!=bool(request)
    rec[arm]=dict(**base,arm=arm,source=source,reason=why,swaps=cnt,request=request,depends=dep,
      reusable=int(bool(source)),needs_job=int(request==arm),followup=int(extra),
      conditional=int(source=='A' and r.conditional and not (hasB and not len(cuts))))
 setarm('A','A','archived_native',0)
 if hasB:setarm('B','B','archived_h17',len(cuts))
 elif absent(0):setarm('B','A','no_native_gate',0)
 else:setarm('B','','need_full_h17',request='B')
 for arm,s in list(starts.items())[1:]:
    src=alias(s)
    if has20 and arm=='D':
        setarm(arm,'D20','archived_late',late.changed)
    elif src=='B':
        setarm(arm,'B','no_earlier_swap',len(cuts))
    elif src=='A':
        why='late_unchanged' if has20 and s>4096 and late.changed==0 else ('short_native' if (complete and coverage<=s) or (not complete and r.A_length+36<=s) else 'no_suffix_gate')
        setarm(arm,'A',why,0)
    elif has20 and arm=='C' and absent(1024,4096):
        setarm(arm,'D20','no_gate_between_starts',late.changed)
    else:
        same=[k for k,v in starts.items() if v<s and absent(v,s)]
        if same:
            y=rec[same[-1]]
            setarm(arm,y['source'],'same_start_path_'+same[-1],y['swaps'],y['request'])
        else:
            setarm(arm,'','suffix_requires_local_check' if complete else 'inspect_native_and_replay',request=arm)
 if has20:setarm('F','F20','archived_early',cost)
 elif hasB and cost==len(cuts):setarm('F','B','no_late_swap',cost)
 elif (hasB and cost==0) or (not hasB and absent(0,4096)):setarm('F','A','no_early_swap',0);cost=0
 else:setarm('F','','disable_at_4096' if hasB else 'only_if_B_swaps_both_sides',cost,'F','' if hasB else 'B',int(not hasB))
 d=rec['D']
 if cost==0:setarm('G','A','zero_budget',0)
 elif d['swaps']==0:setarm('G',d['source'],'no_late_swap_D',0)
 elif d['swaps'] is not None and cost is not None and d['swaps']<=cost:
    setarm('G',d['source'],'D_within_cap',d['swaps'])
 elif d['swaps'] is not None and cost is not None and d['swaps']>cost:
    setarm('G','','D_exceeds_cap',cost,'G')
 else:
    # Decide after D, sharing its trajectory until the first swap beyond budget.
    deps=[d['request']] if d['request'] else []
    if cost is None:deps.append('B')
    setarm('G','','only_if_D_exceeds_positive_cap',request='G',dep='+'.join(dict.fromkeys(deps)),extra=1)
 for arm,row in rec.items():
    row['cap_G']=cost
    row['reuse_ref']='B' if row['source']=='A' and hasB and not len(cuts) and r.conditional else row['source']
    row['has_B']=int(hasB)
    row['control_conditional']=int(r.conditional)
    s=starts.get(arm,4096 if arm=='G' else 0)
    row['start']=s
    row['stop']=4096 if arm=='F' else ''
    row['known_native_gates']=sum(ga>=s) if trusted else None
    if row['source']=='B':assert hasB
    if row['source']=='A':row['length']=r.A_length
    elif row['source']=='B':row['length']=r.B_length
    elif row['source']=='F20':row['length']=early.length
    elif row['source']=='D20':row['length']=late.length
    if row['source'] in ('A','B') and hasB:row['score']=r.native if row['source']=='A' else r.h17
    if row['source']=='F20':row['score']=early.correct
    if row['source']=='D20':row['score']=late.correct
    if row['reuse_ref']=='B':row['length']=r.B_length;row['score']=r.h17
    if row['needs_job']:
        others=[k for k,v in rec.items() if v['request']==arm]
        requests.append(dict(**row,covers='+'.join(others),key_B=r.key,key_A=r.A_ref,native_tag=r.a_tag,
          job_id=hashlib.sha256((r.job+'|'+arm).encode()).hexdigest()[:20]))
    arms.append(row)
 case.append(dict(**base,A_length=r.A_length,B_length=r.B_length,A_log_scope='full' if complete else 'partial' if trusted else 'other' if have_log else 'none',
    first_B=None if not len(cuts) else first,last_B=None if not len(cuts) else cuts[-1],F_budget=cost,
    D_swaps=d['swaps'],verified_h20=int(has20),clean=r.clean,strict=r.strict,conditional=int(r.conditional),
    reused=sum(z['reusable'] for z in rec.values()),stage1=sum(z['needs_job']-z['followup'] for z in rec.values()),
    stage2=sum(z['followup'] for z in rec.values()),merged=sum(not z['reusable'] and not z['needs_job'] for z in rec.values())))
p=pd.DataFrame(arms);c=pd.DataFrame(case);jobs=pd.DataFrame(requests)
assert jobs.job_id.is_unique
save(p,'arms.csv.gz');save(c,'cases.csv');save(jobs,'queue_all.csv.gz');save(tests,'h20_check.csv')
save(p[(p.cohort=='main')&p.reusable.eq(1)],'reuse_main.csv.gz')
save(jobs[jobs.reason.eq('D_exceeds_cap')].merge(t.reset_index().query("arm=='late'")[['uid','mode','trace','trace_sha','changed']],on=['uid','mode'],validate='1:1').sort_values(['uid','mode']),'pilot_g_aime.csv')
pack=p[p.cohort.eq('main')].groupby(['uid','bench'],as_index=False)[['reusable','conditional','needs_job','followup']].sum()
pack['ready']=pack.reusable.eq(14)
pack['stage1']=pack.needs_job-pack.followup
save(pack,'paired_readiness.csv')
for which,part in [('main',jobs.cohort.eq('main')),('extra',jobs.cohort.ne('main'))]:
 for stage in [0,1]:
    save(jobs[part&jobs.followup.eq(stage)].sort_values(['arm','mode','bench','uid']),'plan_%s_stage%d.csv'%(which,stage+1))
def summarize(d):
 n=len(d);reuse=d.reusable.sum();now=(d.needs_job-d.followup).sum();later=d.followup.sum()
 return dict(slots=n,reuse=reuse,conditional=d.conditional.sum(),pending=n-reuse,merged=n-reuse-now-later,stage1=now,stage2=later,max_new=now+later)
results=[]
for scope,ix in {'main':c.cohort.eq('main'),'graded':c.clean.eq(True),'strict':c.strict.eq(True),
    'A_only':c.cohort.eq('A_only'),'training':c.cohort.eq('training'),'H200_extra':c.platform.eq('H200')&c.cohort.ne('main'),
    'train_H200':c.cohort.eq('training')&c.platform.eq('H200'),'train_PPU':c.platform.eq('PPU'),
    'bench_all':c.cohort.ne('training'),'all':c.job.notna()}.items():
 sub=p[p.job.isin(c.loc[ix,'job'])]
 for m in ['Q','K','both']:
    w=sub if m=='both' else sub[sub['mode']==m]
    for b in ['any']+sorted(w.bench.unique()):
        u=w if b=='any' else w[w.bench==b]
        for arm in ['all','CDEFG']+list('ABCDEFG'):
            d=u if arm=='all' else u[u.arm.isin(list(arm))]
            results.append(dict(scope=scope,mode=m,bench=b,arm=arm,**summarize(d)))
z=pd.DataFrame(results);save(z,'budget.csv')
save(p.groupby(['cohort','mode','arm','reason','source'],dropna=False).size().reset_index(name='n'),'reasons.csv')
print(z.query("scope=='main' and bench=='any' and (mode=='both' or arm=='all')").to_string(index=False))
print(z.query("bench=='any' and mode=='both' and arm=='all'").to_string(index=False))
print(c[c.cohort=='main'].groupby('A_log_scope').size())

"""Nested task-matched plans. No outcomes, post-fork quantities or model scores enter selection."""
import numpy as np,pandas as pd,hashlib,math
from pathlib import Path
from statistics import NormalDist
from collections import Counter
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
def save(x,f):pd.DataFrame(x).to_csv(D/(f+'.csv'),index=False,float_format='%.10g',lineterminator='\n')
def rank(k):return hashlib.sha256(('13101/'+str(k)).encode()).hexdigest()
cells=[(m,k) for k in ('Mixed','Pure') for m in 'QK']
d=read('candidates.csv.gz')
x=read('previous.csv');r=read('recovered.csv')
assert r.state.is_unique and not set(r.state)&set(x.state)
z=pd.concat([x[x.top2],r],ignore_index=True)
assert len(z)==745
iv=read('inventory.csv')
d['alt_cached']=d.state.isin(r.state)
d['bfB']=d.bf.eq('B')
d['local_known_pair']=d.historical|d.alt_cached
save(d.groupby(['src','split','mode','kind','gate','bf']).agg(count=('key','size'),tasks=('uid','nunique'),old=('historical','sum'),extra=('alt_cached','sum'),both=('local_known_pair','sum')).reset_index(),'coverage')
u=d.query("split=='train' and src=='H64' and gate==1").copy()
assert u.new.eq(1).all() and (u.chosen=='A').all() and not u.local_known_pair.any()
u['hash']=u.state.map(rank)
u['depth']=np.searchsorted([2048,4096,8192],u.block,side='right')
# Reserve scarce Mixed blocks first. Each task contributes quartets for the same BF winner stratum.
parts=[];quota=[]
for uid,w in u.groupby('uid'):
    reserved=set()
    for flag in [True,False]:
        buckets={}
        for m,k in cells:
            a=w[(w['mode']==m)&(w.kind==k)&(w.bfB==flag)].sort_values('hash').drop_duplicates('block')
            buckets[m,k]=[v for v in a.index if (m,u.at[v,'block']) not in reserved]
        chunk=[]
        used=Counter()
        while all(buckets.values()):
            ids=[];ban=set(reserved);fail=False
            for m,k in cells:
                ok=[v for v in buckets[m,k] if (m,u.at[v,'block']) not in ban]
                if not ok:fail=True;break
                # Balance absolute depth. For Pure protect remaining Mixed blocks.
                def priority(v):
                    prefer=int(k=='Pure' and (u.at[v,'block'] in mixed[m]))
                    return prefer,used[m,k,u.at[v,'depth']],u.at[v,'hash']
                if k=='Pure':
                    mixed={m:set(w.loc[(w['mode']==m)&(w.kind=='Mixed'),'block'])}
                v=min(ok,key=priority)
                ids.append(v);ban.add((m,u.at[v,'block']))
            if fail:break
            reserved=ban
            for (m,k),v in zip(cells,ids):
                used[m,k,u.at[v,'depth']]+=1
                buckets[m,k].remove(v)
            chunk.append(ids)
        parts.extend([(uid,flag,i,ids) for i,ids in enumerate(chunk)])
        quota.append(dict(uid=uid,bfB=flag,quartets=len(chunk)))
save(quota,'supply')
# Interleave BF winner B and other cases, rotate through tasks before repeating.
order=[];seen=Counter();flagcount=Counter()
while parts:
    prefer=flagcount[True]<=flagcount[False]
    best=min(parts,key=lambda t:(t[1]!=prefer,seen[t[0]],t[2],rank(t[0])))
    parts.remove(best);order.append(best)
    seen[best[0]]+=1;flagcount[best[1]]+=1
print('quartets',len(order),'tasks',len(seen),flagcount,flush=True)
rows=[]
for num,(uid,flag,_,ids) in enumerate(order,1):
    for v in ids:
        a=u.loc[v].to_dict()
        a.update(stage=next((str(lv) for lv in [64,128,256] if num<=lv),'reserve'),quartet=num,
                 job='H131_'+a['exact'][:24],branch='B',open_pos=a['B'],write_token=a['tokB'],observe_pos=a['A'],
                 abs_A=a['block']+a['A'],abs_B=a['block']+a['B'],trace_sha=iv.set_index('key').at[a['key'],'sha'])
        rows.append(a)
p=pd.DataFrame(rows)
assert len(p)>=4*256
assert not p.duplicated(['key','block']).any()
cols='stage quartet job uid domain mode kind key block step n ix A B tokA tokB pA pB masks gap bf bfB depth abs_A abs_B branch open_pos write_token observe_pos prefix state exact trace_sha'.split()
save(p[cols],'plan')
save(p.loc[p.quartet<=64,cols],'pilot')
q=p[p.bfB].copy()
q['bf_quartet']=q.quartet.rank(method='dense').astype(int)
save(q[['bf_quartet']+cols],'bf_winner_only')
jobs=[];tasks=[]
for lv in [64,128,256,len(order)]:
    b=p[p.quartet<=lv]
    jobs.append(dict(per_cell=lv,pairs=len(b),tasks=b.uid.nunique(),bfB_pairs=int(b.bfB.sum()),math=int(b.domain.eq('math').sum()),code=int(b.domain.eq('code').sum()),
        reuse_A=len(b),new_B_once=len(b),full_for_local=0,full_if_graded=len(b),full_both_if_strict=2*len(b),prefix_steps_naive=int((b.n-1).sum())))
    for uid,y in b.groupby('uid'):
        tasks.append(dict(per_cell=lv,uid=uid,pairs=len(y),per_task_cell=len(y)//4,bfB=len(y[y.bfB])//4,first=int(y.quartet.min()),last=int(y.quartet.max())))
save(tasks,'task_counts');save(jobs,'budget')
print(pd.DataFrame(jobs).to_string(index=False))
# Two distinct questions: raw training pairs vs directional labels for evaluation.
coverage=[];need=[];power=[]
normal=NormalDist()
for m,k in cells:
    sel=lambda a:a[(a['mode']==m)&(a.kind==k)]
    a=sel(x);b=sel(x[x.top2]);c=sel(r);e=sel(z)
    n=len(e);known=int(e.bound.ne(0).sum());pos=int((e.bound>0).sum())
    frac=known/n;share=pos/known
    # Wilson interval only as a scenario, observations need not be independent.
    h=normal.inv_cdf(.975);den=1+h*h/n
    low=(frac+h*h/(2*n)-h*math.sqrt(frac*(1-frac)/n+h*h/(4*n*n)))/den
    coverage.append(dict(mode=m,kind=k,h130_all=len(a),h130_top2=len(b),recovered=len(c),with_complete_alt=int(c.complete_alt.sum()),raw=n,
       known=known,positive=pos,negative=known-pos,tasks=e.uid.nunique(),yield_known=frac,low_scenario=low,
       train_available=len(sel(u)),train_distinct_blocks=len(sel(u).drop_duplicates(['key','block'])),bfB=int(sel(u).bfB.sum())))
    for lv in [64,128,256,512,1024]:
        need.append(dict(mode=m,kind=k,goal=lv,train_pairs=lv,estimated_signs=lv*frac,train_gap_beyond_plan=max(0,lv-len(order)),
            diagnostic_raw_gap=max(0,lv-n),diagnostic_sign_gap=max(0,lv-known),diagnostic_new_for_signs=math.ceil(max(0,lv-known)/frac),
            new_train_for_lv_signs=math.ceil(lv/frac),conservative_for_lv_signs=math.ceil(lv/low)))
    # Planning approximation: two-sided AUC vs 0.5, large-sample null variance (ties ignored).
    for auc in [.55,.575,.6,.625,.65]:
        for alpha in [.05,.05/4]:
            for deff in [1,1.5,2]:
                scale=normal.inv_cdf(1-alpha/2)+normal.inv_cdf(.8)
                for nn in range(2,100000):
                    pp=round(nn*share)
                    if 0<pp<nn and (auc-.5)**2 >= deff*scale**2*(nn+1)/(12*pp*(nn-pp)):break
                power.append(dict(mode=m,kind=k,auc=auc,alpha=alpha,design_effect=deff,known_needed=nn,new_independent_raw=math.ceil(nn/frac),
                        sensitivity_low_yield=math.ceil(nn/low),extra_if_development_only=math.ceil(max(0,nn-known)/frac)))
save(coverage,'baseline');save(need,'targets');save(power,'power')
print(pd.DataFrame(coverage).to_string(index=False))
print(p[p.quartet<=64].groupby('uid').size())

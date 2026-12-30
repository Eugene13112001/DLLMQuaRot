"""Descriptive series, task-level randomization and paired cluster bootstrap."""
from analyze import *
from collections import Counter
import math,platform
def terminal(t):
    for k in range(1,min(256,len(t)//3)+1):
        m=max(64,k*3)
        if len(t)>=m and t[-m:-k]==t[-m+k:]:return k
    return 0
def groups(t):
    yield 'All','All',t
    for k,v in t.groupby('kind'):
        yield 'All',k,v
    for m,w in t.groupby('mode'):
        yield m,'All',w
        for k,v in w.groupby('kind'):yield m,k,v
def exact(uid,y):
    s=pd.Series(np.asarray(y),index=np.asarray(uid)).groupby(level=0).sum()
    assert np.isclose(s,s.astype(int)).all()
    counts={0:1}
    for v in s.astype(int):
        if not v:continue
        z=Counter()
        for a,b in counts.items():z[a-v]+=b;z[a+v]+=b
        counts=z
    return sum(v for a,v in counts.items() if abs(a)>=abs(s.sum()))/sum(counts.values())
def holm(t,col='p'):
    t=pd.DataFrame(t)
    for _,g in t.groupby('family'):
        p=g[col].fillna(1).sort_values()
        t.loc[p.index,'holm']=np.maximum.accumulate(p.values*np.arange(len(g),0,-1)).clip(max=1)
    t.loc[t[col].isna(),'holm']=np.nan
    return t
def both(t):
    return [('all',t),('changed',t[t.changed==1]),('both_eos',t[(t.eos_n*t.eos_f)==1]),('no_expr',t[t.noninteger==0]),
            ('a',t[t.side=='a']),('b',t[t.side=='b']),('refB',t[t.ref=='B']),('initially_same',t[t.same_initial==1]),
            ('neighbor',t[t.adjacent==1]),('disjoint',t[t.adjacent==0]),('single_step',t[t.fast==1]),('multiple',t[t.fast==0]),
            ('immediate',t[t['first']==1]),('late',t[t['first']>1]),('confidence_up',t[t.dp>0]),('confidence_flat_or_down',t[t.dp<=0]),
            ('toward',t[t.bf_motion=='toward']),('away',t[t.bf_motion=='away']),('initial_only',t[t.only_value==1]),
            ('spread',t[t.n_diff>0]),('no2060',t[t.uid!='aime/2060'])]
def result(t,name,q,k,y):
    v=t[y]
    return dict(sample=name,mode=q,kind=k,n=len(t),tasks=t.uid.nunique(),decisive_tasks=t.uid[v!=0].nunique(),help=(v==1).sum(),
        harm=(v==-1).sum(),tie=(v==0).sum(),net=v.sum(),mean=v.mean(),taskmean=t.groupby('uid')[y].mean().mean(),
        p=exact(t.uid,v) if t.uid[v!=0].nunique()>=3 else np.nan)
tests=[];boots={};rng=np.random.default_rng(137001)
def contrast(t,y,by,name,family,minimum=5):
    u=t.dropna(subset=[y,by])
    if set(u[by])!={0,1}:return
    a=u[u[by]==1];b=u[u[by]==0];ids=sorted(set(u.uid))
    x=np.array([v.groupby('uid')[y].agg(fun).reindex(ids,fill_value=0) for v in [a,b] for fun in ['sum','size']]).T
    diff=a[y].mean()-b[y].mean()
    z=dict(family=family,comparison=name,metric=y,group=by,n1=len(a),n0=len(b),tasks1=a.uid.nunique(),tasks0=b.uid.nunique(),
        mean1=a[y].mean(),mean0=b[y].mean(),delta=diff,shared_tasks=len(set(a.uid)&set(b.uid)),lo=np.nan,hi=np.nan,p=np.nan)
    if min(z['tasks1'],z['tasks0'])>=minimum:
        samples=[]
        for _ in range(20):
            m=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=1000)@x
            m=m[(m[:,1]>0)&(m[:,3]>0)]
            samples.extend(m[:,0]/m[:,1]-m[:,2]/m[:,3])
        v=np.asarray(samples);boots['row_'+str(len(tests))]=v
        z['lo'],z['hi']=np.quantile(v,[.025,.975])
        z['p']=(1+(abs(v-diff)>=abs(diff)-1e-12).sum())/(1+len(v))
    tests.append(z)
d=read('direct')
seq={(i,s):t for i,s,t in lines('suffix')}
for col,col2 in [('natural','n'),('forced','f')]:
    d['repeat_'+col2]=[terminal(seq[r.id,getattr(r,col)]) for r in d.itertuples()]
d['fast']=(d.wait==1).astype(int);d['changed_at_first']=(d['first']==1).astype(int)
d['both_eos']=d.eos_n*d.eos_f
save(d,'controls_annotated.csv')
s=[]
for name,t in both(d):
    for q,k,g in groups(t):
        if not len(g):continue
        s.append(dict(**result(g,name,q,k,'effect'),family='base' if name=='all' else 'slices',
             changed=g.changed.sum(),completed_n=g.eos_n.sum(),completed_f=g.eos_f.sum(),confidence=g.confidence_up.sum(),
             only=g.only_value.sum(),other=g.other_change.sum(),post_flip=(g.post_flip>0).sum(),post_n=g.post_flip.count()))
save(holm(s),'controlled_stats.csv')
s=[]
for k,t in d.groupby(['mode','kind','verdict','fast']):
    s.append(dict(mode=k[0],kind=k[1],outcome=k[2],fast=k[3],n=len(t),revised=t.changed.sum(),confidence_up=t.confidence_up.sum(),
        cap_n=(t.eos_n==0).sum(),cap_f=(t.eos_f==0).sum(),repeat_n=(t.repeat_n>0).sum(),repeat_f=(t.repeat_f>0).sum(),
        spread=t.other_change.sum(),only=t.only_value.sum(),p0=t.initial_p.mean(),p1=t.p1.mean(),pw=t.final_p.mean()))
save(s,'channels.csv')
for y in ['fast','adjacent','before_left','same_initial','affected','changed_at_first','confidence_up','other_change']:
    contrast(d[d.changed==1],'effect',y,'revised','controlled')
for n,t in both(d):
    if n in ['all','a','b','both_eos','no2060','immediate','no_expr','refB']:
        contrast(t,'effect','fast',n,'sensitivity')
for q,k,t in groups(d):
    if q+k!='AllAll':contrast(t,'effect','fast',q+k,'sensitivity')
comp=[]
for i,t in d.groupby('id'):
    if t.fast.nunique()<2:continue
    a=t[t.fast==1].iloc[0];b=t[t.fast==0].iloc[0]
    comp.append(dict(id=i,uid=a.uid,mode=a['mode'],kind=a.kind,fast_side=a.side,fast_effect=a.effect,slow_effect=b.effect,
        diff=a.effect-b.effect,both_changed=int(a.changed*b.changed)))
e=pd.DataFrame(comp)
save(e,'same_fork.csv')
print('same fork',e['diff'].value_counts().to_dict(),exact(e.uid,e['diff']))
t=pd.read_csv(D/'delays.csv.gz',keep_default_na=False,na_values=[''])
p=read('pairs')
t['immediate']=(t['first']==1).astype(int)
t['fast']=(t.wait==1).astype(int)
t['sole']=t.id.isin(p[p.n_revision==1].id)&(t.changed==1)
t['same_adj']=t.same_initial*t.adjacent
t['mixed']=(t.kind=='Mixed').astype(int)
t['changed_first_and_held']=((t['first']==1)&(t.turns==1)).astype(int)
t['stable']=t['first'].eq(0).astype(int)
t['toward']=t.bf_motion.eq('toward').astype(int);t['away']=t.bf_motion.eq('away').astype(int)
t['third']=t.bf_motion.eq('other').astype(int)
t['semantic']=t.old_role.isin(['word','number']).astype(int)
t['after']=t['first'].gt(1).astype(int)
picks=p.sort_values(['wide','primary','exact','id'],ascending=[False,False,False,True]).drop_duplicates('state')
mech=[];outcomes=[];wf=[]
for name,u in [('raw',t),('unique',t[t.id.isin(picks.id)]),('primary',t[t.main==1]),('exact',t[(t.main*t.exact)==1]),('wide',t[t.wide==1]),('bfB',t[(t.main==1)&(t.ref=='B')]),('H131',t[t.source=='H131'])]:
    for q,k,g in groups(u):
        for sub,v in [('all',g),('same_neighbor',g[g.same_adj==1]),('other_neighbor',g[(g.adjacent==1)&(g.same_initial==0)]),('remote',g[g.adjacent==0]),
                      ('different',g[g.same_initial==0]),('same',g[g.same_initial==1]),('a',g[g.side=='a']),('b',g[g.side=='b']),
                      ('next',g[g.fast==1]),('later',g[g.fast==0]),('revised',g[g.changed==1]),('initial_disagree',g[g.initial_agree==0])]:
            if not len(v):continue
            mech.append(dict(scope=name,mode=q,kind=k,slice=sub,n=len(v),tasks=v.uid.nunique(),forks=v.id.nunique(),
                **{c:v[c].sum() for c in ['immediate','after','stable','changed','changed_first_and_held','return_old','toward','away','third','confidence_up','affected']},
                revision_rate=v.changed.mean(),immediate_rate=v.immediate.mean(),initial_p=v.initial_p.mean(),p1=v.p1.mean(),final_p=v.final_p.mean()))
        lone=g[g.sole & g.delta.notna()]
        for sub,v in [('only_one',lone),('next',lone[lone.fast==1]),('later',lone[lone.fast==0]),('toward',lone[lone.toward==1]),('away',lone[lone.away==1])]:
            if len(v):outcomes.append(dict(**result(v,sub,q,k,'delayed_minus_now'),family=name))
        if k=='Pure' and q=='All':
            v=g[(g.adjacent==1)&(g.side=='a')]
            for role,w in v.groupby('old_role'):
                for same,h in w.groupby('same_initial'):
                    wf.append(dict(scope=name,role=role,same=same,n=len(h),switch=h.immediate.sum(),revision=h.changed.sum()))
    if name in ['primary','unique','exact']:
        for q in ['All','Q','K']:
            v=u if q=='All' else u[u['mode']==q]
            for k in ['Pure','Mixed']:
                w=v[v.kind==k]
                for y in ['immediate','changed']:
                    contrast(w[w.adjacent==1],y,'same_initial',q+k+'_adjacent',name)
                    contrast(w[w.same_initial==0],y,'adjacent',q+k+'_distinct',name)
            for y in ['immediate','changed']:
                contrast(v[(v.kind!='unknown')&(v.same_initial==0)],y,'mixed',q+'_distinct',name)
save(mech,'mechanisms.csv');save(holm(outcomes),'single_revision.csv');save(wf,'role_check.csv')
save(holm(tests),'contrasts.csv');np.savez_compressed(D/'bootstrap.npz',**boots)
print(holm(tests).query("family=='controlled' or (family=='primary' and comparison.str.startswith('All'))",engine='python').round(4).to_string(index=False))
(D/'runtime.json').write_bytes(js.dumps(dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,seed=137001,bootstrap=20000)))

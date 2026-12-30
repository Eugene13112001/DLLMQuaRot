"""Unadjusted frequency tables, exact task sign flips and task bootstrap for first-change contrasts."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json,platform,orjson
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
def save(t,name):pd.DataFrame(t).to_csv(D/(name+'.csv'),index=False,lineterminator='\n',float_format='%.12g')
g=read('timing.csv');x=g[g.main==1].copy();c=read('controlled.csv')
def holm(t,col='p'):
    a=t[col].fillna(1).sort_values()
    t.loc[a.index,'holm']=np.minimum(1,np.maximum.accumulate(a.to_numpy()*np.arange(len(a),0,-1)))
    t.loc[t[col].isna(),'holm']=np.nan
def exact(s):
    # Independent random signs at task level, not at event level.
    weights=np.abs(np.asarray(s,dtype=int));p=np.array([1.])
    for w in weights[weights>0]:
        p=(np.pad(p,(0,2*w))+np.pad(p,(2*w,0)))*.5
    return float(p[abs(np.arange(len(p))-len(p)//2)>=abs(sum(s))].sum())
def parts(d):
    yield 'All','All',d
    for q in ['K','Q']:
        for k in ['Pure','Mixed']:yield q,k,d[(d['mode']==q)&(d.kind==k)]
def summarize(t,key='delta'):
    v=t[key];f=int((v==1).sum());l=int((v==-1).sum());n=int(v.count())
    return dict(n=len(t),graded=n,tasks=t.uid.nunique(),active_tasks=t.loc[v.abs()==1,'uid'].nunique(),fixed=f,spoiled=l,ties=n-f-l,
                net=f-l,pp=(100*(f-l)/n if n else np.nan),p=exact(t.groupby('uid')[key].sum()) if n else np.nan)
def detail(t):
    return dict(**summarize(t),Awrong=int((t.goldA==0).sum()),Aright=int((t.goldA==1).sum()),
        at_write_a=int(t.a_at_write.sum()),at_write_b=int(t.b_at_write.sum()),later_a=int(t.a_returned.sum()),later_b=int(t.b_returned.sum()),
        changed_a=int(t.a_changed.sum()),changed_b=int(t.b_changed.sum()),local=int(t.local.sum()))
rows=[];by_step=[];direct=[]
shared=x.groupby('uid')['mode'].nunique()
scopes={'primary':x,'H134':g[g.row.notna()&g.delta.notna()],'H134_clean':g[g.row.notna()&g.delta.notna()&(g.free>=0)&(g.local==1)],
        'historical':x[x.source=='historical'],'added':x[x.source=='H131'],'wide':g[g.wide==1],
        'no_review':x[x.review==0],'exact':x[x.exact==1],'same_block_only':x[x.free>=0],
        'local_clean':x[(x.free>=0)&(x.local==1)],'local_clean_exact':x[(x.free>=0)&(x.local==1)&(x.exact==1)],
        'no_further':x[x.free==99999],'both_pending':x[x.pending==1],'BF_B':x[x.ref=='B'],
        'common_tasks':x[x.uid.isin(shared[shared==2].index)],'controls':g[g.source=='H94'],
        'outside_H134':x[~x.uid.isin(g[g.row.notna()].uid)],'ungraded':g[g.delta.isna()],
        'all_records':g,'secondary':g[g.source=='secondary'],'H104':g[g.source=='H104']}
for name,y in scopes.items():
    for q,k,t in parts(y):
        for f in ['timing','a_phase','b_phase']:
            for label,v in t.groupby(f):
                rows.append(dict(scope=name,mode=q,kind=k,measure=f,level=label,**detail(v)))
        if name in ['primary','exact','local_clean','H134','H134_clean','controls','wide','all_records']:
            for f in ['joint','earliest','a_bin','b_bin','a_pattern','b_pattern','a_first','b_first','a_last','b_last']:
                for label,v in t.groupby(f):
                    by_step.append(dict(scope=name,mode=q,kind=k,measure=f,level=label,**summarize(v)))
        if name=='primary':
            for side in ['a','b']:
                for time in range(1,1+int(t[side+'_wait'].max())):
                    risk=t[(t[side+'_wait']>=time)&((t[side+'_first']==0)|(t[side+'_first']>=time))]
                    z=risk[risk[side+'_first']==time]
                    direct.append(dict(mode=q,kind=k,side=side,time=time,at_risk=len(risk),**summarize(z)))
for f,tab in [('frequency',rows),('steps',by_step),('risk_sets',direct)]:
    a=pd.DataFrame(tab);holm(a);save(a,f)
checks=[]
for q,k,y in parts(c):
    for diff,keys in [('B-A',['A_phase','B_phase']),('B-C',['B_phase']),('E-A',['A_phase']),('C-E',['A_phase','B_phase'])]:
        checks.append(dict(mode=q,kind=k,contrast=diff,phase='all',group='all',**summarize(y,diff)))
        for f in keys:
            for label,v in y.groupby(f):checks.append(dict(mode=q,kind=k,contrast=diff,phase=f,group=label,**summarize(v,diff)))
a=pd.DataFrame(checks);holm(a);save(a,'control_stats')
print('Tables ready',len(rows),len(by_step),flush=True)
seed=135001;reps=20000;rng=np.random.default_rng(seed)
uid=np.array(sorted(x.uid.unique()));M=len(uid)
W=rng.multinomial(M,np.full(M,1/M),size=reps).astype('i2')
np.savez_compressed(D/'bootstrap.npz',tasks=uid,counts=W,seed=seed)
weights=W.astype(float)
def design(t):
    a=t.groupby('uid').delta.agg(['sum','size']).reindex(uid,fill_value=0)
    return a.to_numpy(float)
def compare(t,f,scope,q,k):
    late=t[t[f]=='late'];soon=t[t[f]=='immediate']
    a,b=design(late),design(soon)
    desc=dict(scope=scope,mode=q,kind=k,measure=f,n_late=len(late),n_immediate=len(soon),
        tasks_late=late.uid.nunique(),tasks_immediate=soon.uid.nunique(),active_late=late.loc[late.delta!=0,'uid'].nunique(),
        active_immediate=soon.loc[soon.delta!=0,'uid'].nunique(),net_late=int(late.delta.sum()),net_immediate=int(soon.delta.sum()))
    effect=100*(late.delta.mean()-soon.delta.mean())
    desc.update(diff_pp=effect,lo=np.nan,hi=np.nan,p=np.nan)
    if min(desc['tasks_late'],desc['tasks_immediate'])>=10 and min(desc['active_late'],desc['active_immediate'])>=3:
        s=weights@np.column_stack([a,b]);s=s[(s[:,1]>0)&(s[:,3]>0)]
        z=100*(s[:,0]/s[:,1]-s[:,2]/s[:,3])
        desc['lo'],desc['hi']=np.percentile(z,[2.5,97.5])
        desc['p']=(1+(abs(z-effect)>=abs(effect)-1e-10).sum())/(len(z)+1)
    return desc
tests=[]
for name in ['primary','local_clean','exact','same_block_only','BF_B','common_tasks','no_review','H134','outside_H134','eligible']:
    for q,k,t in parts(x if name=='eligible' else scopes[name]):
        for f,w in [('timing','pending'),('a_phase','a_wait'),('b_phase','b_wait')]:
            z=t if name!='eligible' else t[t[w]>=(1 if f=='timing' else 2)]
            tests.append(compare(z,f,name,q,k))
a=pd.DataFrame(tests)
for j,sub in a.groupby(a.scope=='primary'):
    b=sub.copy();holm(b);a.loc[b.index,'holm']=b.holm
save(a,'contrasts')
print(a[a.scope=='primary'].round(4).to_string(index=False))
# Does a different net balance in Q vs K hold at the task level? Resample shared tasks together.
out=[]
for k in ['Pure','Mixed']:
    for f in ['timing','a_phase','b_phase']:
        sub=a[(a.scope=='primary')&(a.kind==k)&(a.measure==f)].set_index('mode')
        eff=sub.at['K','diff_pp']-sub.at['Q','diff_pp']
        r=dict(kind=k,measure=f,K_minus_Q=eff,lo=np.nan,hi=np.nan,p=np.nan)
        if sub.p.notna().all():
            mat=weights@np.column_stack([design(x[(x.kind==k)&(x['mode']==q)&(x[f]==t)]) for q in ['K','Q'] for t in ['late','immediate']])
            mat=mat[(mat[:,1::2]>0).all(axis=1)]
            y=100*(mat[:,::2]/mat[:,1::2])@np.array([1,-1,-1,1])
            r['lo'],r['hi']=np.percentile(y,[2.5,97.5]);r['p']=(1+(abs(y-eff)>=abs(eff)-1e-10).sum())/(len(y)+1)
        out.append(r)
a=pd.DataFrame(out);holm(a);save(a,'interaction')
print(a)
(D/'runtime.json').write_text(json.dumps(dict(seed=seed,bootstrap=reps,python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,orjson=orjson.__version__),indent=2)+'\n')

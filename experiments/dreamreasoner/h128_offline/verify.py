"""Independent replay checks and within-task sensitivity analyses."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,json
from scipy.stats import mannwhitneyu
D=Path('out/h128_offline')
def r(name):return pd.read_csv(D/name,low_memory=False)
def save(t,name):pd.DataFrame(t).to_csv(D/name,index=False,lineterminator='\n',float_format='%.10g')
x=r('responses.csv.gz')
assert x.id.is_unique and len(x)==3401 and len(r('forced_contrasts.csv.gz'))==185
assert len(r('controlled_audit.csv'))==148
assert r('controlled_audit.csv').groupby('fid').prefix.nunique().eq(1).all()
def extract(s):
    v=json.loads(s)
    t0,p0=v[0];t1,p1=v[1]
    if t0==t1:return p0-p1,p0-p1
    return max(p0-p1,p0+p1-1),p0
for row in x.itertuples():
    alo,ahi=extract(row.a_trajectory);blo,bhi=extract(row.b_trajectory)
    assert np.allclose([blo-ahi,bhi-alo],[row.loss_lo,row.loss_hi])
    assert (1 if blo>ahi+1e-10 else -1 if alo>bhi+1e-10 else 0)==row.bound
    assert row.immediate==row.next_b-row.next_a and row.commit==row.rb-row.ra
keys='source fid left right ln rn A B uid mode'.split()
old=pd.read_csv('out/h107_offline/pairs.csv.gz',low_memory=False)
w=x[keys+['peak','immediate','commit']].merge(old[keys+['flipA','flipB','delayedA','delayedB','C_d']],on=keys,validate='1:1')
assert len(w)==3375 and np.allclose(w.peak,w.C_d)
assert w.immediate.eq(w.flipB-w.flipA).all() and w.commit.eq(w.delayedB-w.delayedA).all()
main=x.query('primary and source=="historical" and delta==delta')
assert len(main)==1308 and main.uid.nunique()==107
rng=np.random.default_rng(12802)
def nulltest(a):
    a=np.asarray(a);a=a[abs(a)>1e-10]
    if len(a)==0:return 1.
    v=abs(a.sum())
    if len(a)<18:
        p=np.array([0.])
        for k in a:p=np.r_[p-k,p+k]
        return (abs(p)>=v-1e-9).mean()
    hits=0
    for _ in range(10):
        p=(2*rng.integers(0,2,(10000,len(a)),dtype=np.int8)-1)@a
        hits+=(abs(p)>=v-1e-9).sum()
    return (hits+1)/100001
def auc(z,metric,target):
    a=z.loc[z[target]==1,metric];b=z.loc[z[target]==0,metric]
    return mannwhitneyu(a,b,method='asymptotic').statistic/len(a)/len(b)
t=r('tests.csv')
for i,row in t.iterrows():
    z=main if row.kind=='all' else main[main.kind==row.kind]
    s=row.metric
    if row.target=='grade_delta':
        z=z[z[s]!=0];a=z[z[s]>0].delta;b=z[z[s]<0].delta
        val=a.mean()-b.mean()
        tmp=(z.delta-z.delta.mean())*np.where(z[s]>0,1/len(a),-1/len(b))
    else:
        z=z[z.commit!=0] if row.target=='commit_side' else z[z.any_flip==1]
        y='side' if row.target=='commit_side' else 'gain'
        val=auc(z,s,y)
        tmp=(z[s].rank()-z[s].rank().mean())*(z[y]-z[y].mean())
    assert len(z)==row.n and abs(val-row.estimate)<1e-9
    # Independence-score sign sensitivity, one sign for both quantizers per task.
    a=tmp.groupby(z.uid).sum()
    if (abs(a)>1e-10).sum()>=8 and pd.notna(row.p):t.at[i,'score_p']=nulltest(a.values)
ix=t.sort_values('score_p').index
t.loc[ix,'score_holm18']=np.minimum(1,np.maximum.accumulate(t.loc[ix,'score_p'].fillna(1)*np.arange(18,0,-1))).where(t.loc[ix,'score_p'].notna())
save(t,'verified_tests.csv')
summ=[];individual=[]
for scope,w0 in [('main',main),('exact',main[main.exact]),('both_pending',main[main.both_pending]),('H123A',r('controlled.csv'))]:
    for k in ('all','Pure','Mixed'):
        g=w0 if k=='all' else w0[w0.kind==k]
        for target in ['side','gain']:
            z=g[g.commit.ne(0)] if target=='side' else g[g.any_flip.eq(1)]
            for s in ['bound','immediate','side_score']:
                points=[]
                for (uid,q),l in z.groupby(['uid','mode']):
                    if l[target].nunique()!=2:continue
                    a=auc(l,s,target)
                    points.append(dict(uid=uid,q=q,auc=a,n=len(l)))
                    individual.append(dict(scope=scope,kind=k,target=target,metric=s,**points[-1]))
                if not points:continue
                v=pd.DataFrame(points).groupby('uid').auc.mean().to_numpy()
                z0=dict(scope=scope,kind=k,target=target,metric=s,task_quant=len(points),tasks=len(v),mean_auc=v.mean(),above=(v>.5).sum(),below=(v<.5).sum(),equal=(v==.5).sum())
                if len(v)>=8:
                    lo,hi=np.quantile(rng.choice(v,(20000,len(v))).mean(1),[.025,.975])
                    z0.update(lo=lo,hi=hi,p=nulltest(v-.5))
                summ.append(z0)
save(individual,'within_task.csv');save(summ,'within_summary.csv')
summary=[]
for sample,g in [('primary',main),('exact',main[main.exact]),('H123A',r('controlled.csv')),('H104',x[x.source=='H104']),('no_lock',main[main.both_pending])]:
    for (q,k,d),l in g.groupby(['mode','kind','bound']):
        summary.append(dict(sample=sample,mode=q,kind=k,direction=d,n=len(l),tasks=l.uid.nunique(),revised_only_a=(l.commit==-1).sum(),revised_only_b=(l.commit==1).sum(),graded=l.delta.count(),gain=l.delta.eq(1).sum(),harm=l.delta.eq(-1).sum(),tie=l.delta.eq(0).sum()))
save(summary,'by_quantizer.csv')
print('PASS: 3401 envelopes, 3375 independent H107 matches, 18 primary estimates, controlled prefixes and counts.')

# Same tasks for Q and K. For a common pool, bootstrap both AUCs with the same task weights.
pair=[]
rng2=np.random.default_rng(12803)
for sub in ['all','Pure','Mixed']:
    g=main if sub=='all' else main[main.kind==sub]
    u=np.array(sorted(set(g.uid[g['mode']=='K'])&set(g.uid[g['mode']=='Q'])))
    g=g[g.uid.isin(u)]
    weights=rng2.multinomial(len(u),np.ones(len(u))/len(u),size=20000).astype(float)
    for endpoint in ['side','gain']:
        w=g[g.commit.ne(0)] if endpoint=='side' else g[g.any_flip.eq(1)]
        vals=dict(kind=sub,target=endpoint,shared_tasks=len(u))
        draws={}
        for q in ['Q','K']:
            t0=w[w['mode']==q]
            a=t0[t0[endpoint]==1];b=t0[t0[endpoint]==0]
            vals[q+'_n']=len(t0)
            if a.empty or b.empty:continue
            i=np.searchsorted(u,a.uid);j=np.searchsorted(u,b.uid)
            cmp=a['bound'].values[:,None]-b['bound'].values[None,:]
            mat=np.zeros((len(u),len(u)))
            np.add.at(mat,(i[:,None],j[None,:]),(cmp>0)+.5*(cmp==0))
            vals[q+'_auc']=mat.sum()/len(a)/len(b)
            if min(a.uid.nunique(),b.uid.nunique())>=5:
                with np.errstate(invalid='ignore'):
                    draws[q]=(weights@mat*weights).sum(1)/weights[:,i].sum(1)/weights[:,j].sum(1)
        if 'Q_auc' in vals and 'K_auc' in vals:vals['gap']=vals['Q_auc']-vals['K_auc']
        if len(draws)==2:
            vv=draws['Q']-draws['K'];vv=vv[np.isfinite(vv)]
            vals['lo'],vals['hi']=np.quantile(vv,[.025,.975])
            vals['p']=(1+(abs(vv-vals['gap'])>=abs(vals['gap'])).sum())/(1+len(vv))
        pair.append(vals)
save(pair,'shared_tasks.csv')
print(pd.DataFrame(pair).round(4).to_string(index=False))

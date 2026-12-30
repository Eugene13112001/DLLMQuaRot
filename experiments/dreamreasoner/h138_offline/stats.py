"""Paired order contrasts, transfer of risk scores, and cluster-aware diagnostics."""
from fit import *
from scipy.special import ndtr
def sign(g):
    y=g.groupby('uid').effect.sum()
    z=Counter({0:1})
    for j in y[y!=0]:
        a=Counter()
        for v,w in z.items():a[v+j]+=w;a[v-j]+=w
        z=a
    return sum(w for k,w in z.items() if abs(k)>=abs(y.sum()))/sum(z.values())
def effect(t,scope,m,k,rule):
    return dict(scope=scope,mode=m,kind=k,rule=rule,n=len(t),tasks=t.uid.nunique(),wins=(t.effect==1).sum(),losses=(t.effect==-1).sum(),
        ties=(t.effect==0).sum(),net=t.effect.sum(),delta=t.effect.mean(),task_mean=t.groupby('uid').effect.mean().mean(),
        p=sign(t) if t.uid[t.effect!=0].nunique()>=3 else np.nan)
def corr(rows):
    t=pd.DataFrame(rows);return pd.concat([holm(d.copy()) for _,d in t.groupby('scope')])
def influence(y,s):
    y=np.asarray(y)>0;s=np.asarray(s)
    u=np.zeros(len(y))
    if not y.any() or y.all():return np.nan,u
    for positive in [True,False]:
        ix=y==positive;v=np.sort(s[~ix]);z=(np.searchsorted(v,s[ix],side='left')+np.searchsorted(v,s[ix],side='right'))/(2*len(v))
        if positive:a=z.mean()
        else:z=1-z
        u[ix]=(z-z.mean())/len(z)
    return a,u
def compare(d,scope,m,k,label,y,score,base=None):
    f,u=pd.factorize(d.uid);a,v=influence(y,score)
    if base is None:b=.5
    else:b,r=influence(y,base);v-=r
    diff=a-b
    se=p=lo=hi=np.nan
    if len(u)>=10 and min(len(set(f[y>0])),len(set(f[y<=0])))>=5:
        g=np.bincount(f,weights=v)
        se=np.sqrt((g@g)*len(u)/(len(u)-1))
        if se>1e-10:lo,hi=diff-1.96*se,diff+1.96*se;p=2*ndtr(-abs(diff)/se)
    return dict(scope=scope,mode=m,kind=k,score=label,n=len(d),tasks=len(u),positive=int((y>0).sum()),auc=a,ref=b,delta=diff,lo_delta=lo,hi_delta=hi,p=p)
m=np.load(D/'models.npz')
def transfer(d):
    # Evaluate a risk readout fitted only to delayed positions from other task folds.
    for route in ['cross','pool']:
        for name,cols in [('pre',pre),('plus',post)]:
            v=np.zeros(len(d));X=d[cols].values.astype(float)
            for i,r in d.iterrows():
                target='All' if route=='pool' else r['mode']
                w=m[f'token_0_{route}_{name}_{target}_{r.fold}'];n=len(cols);b=w[:n+1]
                x=((X[i]-w[n+1:2*n+1])/w[-n:]).clip(-5,5)
                v[i]=expit(b[0]+x@b[1:])
            d[route+'_risk_'+name]=v
a=read('token_predictions.csv');v=read('value_predictions.csv')
transfer(v);save(v,'joined_predictions.csv')
tests=[];effects=[];tab=[]
for base,x,col in [('observed',a,'revised'),('paired',v,'later_change')]:
    for q,k,t in groups(x):
        pre0=t.cross_pre if base=='observed' else t.cross_risk_pre
        post0=t.cross_plus if base=='observed' else t.cross_risk_plus
        for label,s,b in [('low_p1',-t.p1,None),('risk_plus',post0,None),('gain_vs_pre',post0,pre0),('gain_vs_conf',post0,-t.p1)]:
            tests.append(compare(t,base,q,k,label,t[col],s,b))
        for low,u in t.groupby(t.p1<.5):
            tab.append(dict(scope=base,mode=q,kind=k,below_half=int(low),n=len(u),tasks=u.uid.nunique(),changes=u[col].sum(),rate=u[col].mean(),
                 help=(u.effect>0).sum() if 'effect' in u else None,harm=(u.effect<0).sum() if 'effect' in u else None))
for q,k,t in groups(v):
    u=t[t.effect!=0]
    for label,s in [('low_p1',-u.p1),('switch',u.switch),('slow_rise',-u.dp),('cross_risk',u.cross_risk_plus),('pool_risk',u.pool_risk_plus)]:
        tests.append(compare(u,'utility',q,k,label,u.effect,s))
    for label,g in [('all',t),('low',t[t.p1<.5]),('high',t[t.p1>=.5]),('changed',t[t.switch==1]),('stable',t[t.switch==0]),('leader',t[t.margin>=0]),('not_leader',t[t.margin<0]),
                    ('future_changed',t[t.later_change==1]),('future_same',t[t.later_change==0]),('native_first',t[t.target_A==1]),('alt_first',t[t.target_A==0])]:
        if len(g):effects.append(effect(g,'main' if label=='all' else 'slices',q,k,label))
save(corr(tests),'diagnostics.csv');save(tab,'confidence.csv')
g=pd.read_csv(D/'shifted.csv.gz')
for name,u in [('expanded',g.query('main==1 and full_history==1')),('top_remaining',g.query('main==1 and full_history==1 and top_remaining==1')),
               ('block',g.query('main==1 and top_remaining==1 and nprev==1')),('wide',g.query('wide==1 and full_history==1 and nprev==1 and top_remaining==1')),
               ('clean128',v[v.free>=128]),('no_followup',v[v.free==99999]),('exact',v[v.exact==1])]:
    for q,k,t in groups(u):effects.append(effect(t,'sensitivity',q,k,name))
c=read('controls_annotated.csv')
c=c[c.fast==0].copy()
c['agrees_1']=c['first'].ne(1)
for name,u in [('unchanged_at1',c[c.agrees_1]),('changed_at1',c[~c.agrees_1])]:
    for q,k,t in groups(u):effects.append(effect(t,'forced',q,k,name))
save(corr(effects),'effects.csv')
t=pd.read_csv(D/'at_plus1.csv.gz')
# Ticket inventory, not a resumption command. Same prefix copies can have distinct downstream policies.
plan=[]
for key,w in t.groupby('key1'):
    x=w.iloc[0];acts=w.now.unique();assert len(acts)==x.actions
    need='no_other_mask' if x.sole else 'observed_both_review' if x.actions>1 else 'need_wait' if x['now'] else 'need_write'
    plan.append(dict(key1=key,id=x.id,side=x.side,uid=x.uid,mode=x['mode'],kind=x.kind,source=x.key,n=x.n,pos=x.pos,copies=len(w),primary=w.main.max(),
                     stage=need,distinct_grades=w.recorded_grade.nunique(),p1=x.p1,switch=x.switch))
save(plan,'replay_inventory.csv')
print(pd.DataFrame(plan).groupby(['stage','primary']).size())
# Compare both quantizers on shared tasks. Average within uid first.
out=[];shared=[]
for k,g in [('All',v),*v.groupby('kind')]:
    w=g.groupby(['uid','mode']).effect.mean().unstack().dropna().reset_index()
    w['kind']=k;w['effect']=w.Q-w.K;out.append(w)
    if len(w):
        a0=w.effect.to_numpy();rng=np.random.default_rng(13807)
        z=rng.choice([-1,1],(50000,len(w)))@a0
        shared.append(dict(kind=k,n=len(w),Q=w.Q.mean(),K=w.K.mean(),delta=a0.mean(),p=(1+(abs(z)>=abs(a0.sum())-1e-9).sum())/(1+len(z))))
save(holm(pd.DataFrame(shared)),'shared.csv')
save(pd.concat(out),'common_tasks.csv')
print(pd.DataFrame(tests).query("mode=='All' and kind=='All'").round(4).to_string(index=False))

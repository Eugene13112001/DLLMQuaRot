"""Independent task splits. Task-cluster uncertainty for held-out predictions."""
from direct import *
from scipy.special import ndtr
def groups(d):
    yield 'All','All',d
    for m in ['Q','K']:
        for k in ['Pure','Mixed']:yield m,k,d[(d['mode']==m)&(d.kind==k)]
def infl(y,score):
    y=y.astype(bool);m=y.sum();n=len(y)-m
    if not m or not n:return np.nan,np.zeros(len(y))
    w=np.zeros(len(y))
    for pos in [True,False]:
        s=score[y==pos];v=np.sort(score[y!=pos])
        frac=(np.searchsorted(v,s,'left')+np.searchsorted(v,s,'right'))/(2*len(v))
        if pos:theta=frac.mean()
        else:frac=1-frac
        w[y==pos]=(frac-frac.mean())/len(s)
    return theta,w
def interval(effect,u,idx,ok):
    if not ok or not np.isfinite(effect):return [np.nan]*3
    a=np.bincount(idx,weights=u);se=np.sqrt((a@a)*len(a)/(len(a)-1))
    if se<1e-10:return [np.nan]*3
    return effect-1.96*se,effect+1.96*se,2*ndtr(-abs(effect)/se)
def evaluate(t,y,preds,meta):
    y=np.asarray(y,dtype=int);idx,uid=pd.factorize(t.uid);n1=len(set(idx[y==1]));n0=len(set(idx[y==0]))
    ok=min(n0,n1)>=5 and len(uid)>=12
    a,b=infl(y,preds['K4'])
    for tag,s in preds.items():
        w,z=infl(y,s);lo,hi,p=interval(w-.5,z,idx,ok)
        l,h,q=interval(w-a,z-b,idx,ok)
        yield dict(**meta,model=tag,n=len(t),tasks=len(uid),positive=y.sum(),negative=len(y)-y.sum(),pos_tasks=n1,neg_tasks=n0,
               auc=w,lo=lo+.5,hi=hi+.5,p=p,vs_K4=w-a,delta_lo=l,delta_hi=h,p_gain=q)
def adjust(df,mask):
    for col,name in [('p','holm'),('p_gain','holm_gain')]:
        for _,v in df.groupby(mask):
            u=v if col=='p' else v[v.model!='K4']
            p=u[col].fillna(1).sort_values()
            df.loc[p.index,name]=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
            df.loc[df[col].isna(),name]=np.nan
    return df
def local():
    s=pd.read_csv(D/'local_predictions.csv.gz')
    rows=[]
    for src,z in [('both',s),*s.groupby('src')]:
        for side,d in z.groupby('side'):
            for q,k,t in groups(d):
                if not len(t):continue
                for route in ['pooled','cross']:
                    for target in ['change','late']:
                        scores={f:t[f'{route}_{target}_{f}'].to_numpy() for f in ['K4','H','KH']}
                        rows.extend(evaluate(t,t[target],scores,dict(src=src,side=side,mode=q,kind=k,route=route,target=target)))
    a=pd.DataFrame(rows);adjust(a,(a.src=='both')&(a.route=='cross')&(a.target=='change'))
    save(a,'local_metrics.csv')
    print(a.query("src=='both' and route=='cross' and target=='change' and model=='KH'")[['side','mode','kind','n','auc','vs_K4','holm_gain']].round(4).to_string(index=False),flush=True)
def paired():
    pred=pd.read_csv(D/'predictions.csv');g=pred[pred.main==1]
    obs=[];policy=[];proxies=[]
    for scope,y in [('primary',g),('exact',g[g.exact==1]),('aligned',g[g.aligned]),('local_clean',g[(g.local==1)&(g.free>=0)]),
        ('no_review',g[g.review==0]),('top2',g[g.rank_b==1]),('wide',pred[pred.additional==1]),('changed_only',g[g.a_changed+g.b_changed>0]),
        ('one',g[g.one==1]),('late',g[g.timing=='late'])]:
        for m,k,t in groups(y):
            if not len(t):continue
            u=t[t.delta!=0]
            for route in ['pooled','cross']:
                def scores(t):
                    a={col.split('_')[-1]:t[col].values for col in pred if col.startswith(route+'_dual_')}
                    a['risk']=t[route+'_revB_KH'].values-t[route+'_revA_KH'].values
                    return a
                score=scores(u)
                if scope=='one':
                    score={k:a*(u.b_changed-u.a_changed).values for k,a in score.items()}
                target='keep' if scope=='one' else 'delta'
                obs.extend(evaluate(u,u[target]>0,score,dict(scope=scope,route=route,mode=m,kind=k)))
                for model,s in scores(t).items():
                    decision=s>0
                    gain=(t.delta.to_numpy()*decision)
                    policy.append(dict(scope=scope,route=route,mode=m,kind=k,model=model,n=len(t),tasks=t.uid.nunique(),
                             selected=decision.sum(),fixed=(gain>0).sum(),spoiled=(gain<0).sum(),ties=(decision&(gain==0)).sum(),net=gain.sum(),pp=100*gain.mean()))
            proxies.append(dict(scope=scope,mode=m,kind=k,n=len(t),tasks=t.uid.nunique(),decisive_tasks=u.uid.nunique(),fixed=(t.delta>0).sum(),spoiled=(t.delta<0).sum(),
                    ties=(t.delta==0).sum(),preserve=(t.keep>0).sum(),defer=(t.keep<0).sum()))
    a=pd.DataFrame(obs);adjust(a,a.scope=='primary')
    save(a,'direction_metrics.csv');save(policy,'policies.csv');save(proxies,'counts.csv')
    print(a.query("scope=='primary' and mode=='All'")[['route','model','n','auc','lo','hi','p','holm','vs_K4']].round(4).to_string(index=False))
if __name__=='__main__':local();paired()

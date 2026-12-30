"""One-step readouts. Held-out tasks, cross-quantizer tests, fixed penalties, no future covariates."""
from cohort import *
from scipy.special import expit
from scipy.stats import rankdata
import platform,scipy
pre='p0 old_rank old_remaining_rank distance left same adjacent masks'.split()
post=pre+' p1 dp margin rank switch shock'.split()
def auc(y,v):
    y=np.asarray(y)>0
    a=y.sum();b=len(y)-a
    return (rankdata(v)[y].sum()-a*(a+1)*.5)/(a*b) if a*b else np.nan
def fold(k,i=0):return int(sha(f'H138|{i}|{k}'.encode()),16)%5
def split(d,it):
    f=d.uid.map(lambda k:fold(k,it)).to_numpy()
    for r in ['pool','cross']:
        for k in range(5):
            for m in ['All'] if r=='pool' else ['Q','K']:
                train=(f!=k)&(d['mode'].values!=m)
                test=(f==k)&((d['mode'].values==m)|(r=='pool'))
                tr=np.flatnonzero(train);te=np.flatnonzero(test)
                assert not set(d.uid[tr])&set(d.uid[te])
                if r=='cross':assert not set(d['mode'][tr])&set(d['mode'][te])
                if len(te):yield r,f'{m}_{k}',tr,te
def logit(X,y):
    b=np.zeros(X.shape[1]);l=np.eye(len(b))*10;l[0,0]=0
    for _ in range(30):
        p=expit(X@b)
        a=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+l,X.T@(p-y)+l@b);b-=a
        if max(abs(a))<1e-8:break
    return b
def predict(d,why,it,models,log):
    y=d['effect' if why=='value' else 'revised'].values.astype(float)
    out={};maps={}
    for name,cols in [('pre',pre),('plus',post)]:
        V=d[cols].values.astype(float)
        for route,k,tr,te in split(d,it):
            key=f'{route}_{name}';p=out.setdefault(key,np.full(len(y),np.nan))
            mu=V[tr].mean(0);sd=V[tr].std(0).clip(1e-6)
            x=np.column_stack([np.ones(len(y)),((V-mu)/sd).clip(-5,5)])
            if why=='value':
                z=np.linalg.solve(x[tr].T@x[tr]+np.eye(x.shape[1])*20,x[tr].T)
                b=z@y[tr];p[te]=x[te]@b
                maps.setdefault(key,np.zeros((len(d),len(d))))[np.ix_(te,tr)]=x[te]@z
            else:
                b=logit(x[tr],y[tr]);p[te]=expit(x[te]@b)
            label=f'{why}_{it}_{key}_{k}'
            models[label]=np.r_[b,mu,sd]
            log.append(dict(name=label,endpoint=why,split=it,route=route,features=name,holdout=k,train=len(tr),test=len(te),
                            train_tasks=d.uid[tr].nunique(),test_tasks=d.uid[te].nunique(),overlap=0))
    assert np.isfinite(np.array(list(out.values()))).all()
    return out,maps
def holm(t,col='p'):
    a=t[col].fillna(1).sort_values()
    t.loc[a.index,'holm']=np.maximum.accumulate(a.values*np.arange(len(t),0,-1)).clip(max=1)
    t.loc[t[col].isna(),'holm']=np.nan
    return t
def randomization(v,maps):
    # Refit under 10k task sign flips by applying the grouped ridge solution operator.
    i=np.flatnonzero(v.effect!=0);g=v.iloc[i]
    uid=pd.factorize(g.uid)[0]
    rng=np.random.default_rng(138001);s=rng.choice([-1,1],(10001,max(uid)+1));s[0]=1
    y=g.effect.values*s[:,uid];rows=[];res={'signs':s.astype('i1')}
    for key,m in maps.items():
        score=y@m[np.ix_(i,i)].T
        assert np.allclose(score[0],g[key].values)
        p=y>0;cnt=p.sum(1)
        a=((rankdata(score,axis=1)*p).sum(1)-cnt*(cnt+1)*.5)/(cnt*(len(i)-cnt))
        net=((score>0)*y).sum(1)
        for met,u in [('auc',a),('net',net)]:
            v0=u[0];res[key+'_'+met]=u
            pv=min(1.,2*min(np.mean(u>=v0-1e-10),np.mean(u<=v0+1e-10)))
            rows.append(dict(model=key,metric=met,observed=v0,median=np.median(u[1:]),p=pv))
    np.savez_compressed(D/'permutations.npz',**res)
    h=holm(pd.DataFrame(rows));save(h,'randomization.csv');print(h.round(4).to_string(index=False))
def groups(d):
    yield 'All','All',d
    for k,g in d.groupby('kind'):
        yield 'All',k,g
        for m,v in g.groupby('mode'):yield m,k,v
def summary(v):
    rows=[]
    for scope,g in [('primary',v),('old_exact',v[v.exact==1]),('block_clean',v[v.free>=0]),('clean128',v[v.free>=128]),
        ('no_followup',v[v.free>=99999]),('no_prev_tie',v[v.tied_prev==0]),('no_review',v[v.review==0]),
        ('H131',v[v.source=='H131']),('historical',v[v.source=='historical'])]:
        for m,k,u in groups(g):
            z=u[u.effect!=0]
            for f in ['pool_pre','pool_plus','cross_pre','cross_plus','wait_all','wait_switch','wait_stable','wait_lower','wait_no_rise']:
                decision=u[f]>0
                effect=u.effect*decision;pos=z.effect>0
                rows.append(dict(scope=scope,mode=m,kind=k,method=f,n=len(u),tasks=u.uid.nunique(),decisive_tasks=z.uid.nunique(),
                    help=pos.sum(),harm=(~pos).sum(),ties=len(u)-len(z),hit=((z[f]>0)==pos).sum(),
                    auc=auc(pos,z[f]),selected=decision.sum(),fixed=(effect>0).sum(),spoiled=(effect<0).sum(),net=effect.sum(),
                    correct_now=u.now_grade.sum(),correct_wait=u.wait_grade.sum(),correct_policy=u.now_grade.sum()+effect.sum()))
    save(rows,'policy.csv')
def main():
    g=pd.read_csv(D/'shifted.csv.gz')
    v=g.query('main==1 and full_history==1 and top_remaining==1 and nprev==1').reset_index(drop=True)
    assert (v.old_rank==2).all() and len(v)==304 and v.state.is_unique
    t=pd.read_csv(D/'at_plus1.csv.gz')
    a=t.query('main==1 and now==0').reset_index(drop=True)
    assert not a.key1.duplicated().any()
    weights={};log=[];runs=[];local=[]
    for it in range(10):
        for d,e in [(v,'value'),(a,'token')]:
            pred,maps=predict(d,e,it,weights,log)
            if it==0:
                d['fold']=d.uid.map(fold)
                for k,p in pred.items():d[k]=p
                if e=='value':randomization(v,maps)
            for k,p in pred.items():
                if e=='value':
                    ix=d.effect!=0;y=d.effect[ix].values;sc=p[ix]
                    runs.append(dict(iteration=it,endpoint=e,method=k,auc=auc(y,sc),net=y[sc>0].sum()))
                else:runs.append(dict(iteration=it,endpoint=e,method=k,auc=auc(d.revised,p),net=None))
    v['wait_all']=1;v['wait_switch']=v.switch;v['wait_stable']=1-v.switch
    v['wait_lower']=(v.margin<0).astype(int);v['wait_no_rise']=(v.dp<=0).astype(int)
    summary(v)
    for m,k,t0 in groups(a):
        for f in ['pool_pre','pool_plus','cross_pre','cross_plus','switch','low_conf','low_margin']:
            score=-t0.p1 if f=='low_conf' else -t0.margin if f=='low_margin' else t0[f]
            local.append(dict(mode=m,kind=k,method=f,n=len(t0),tasks=t0.uid.nunique(),revised=t0.revised.sum(),auc=auc(t0.revised,score)))
    save(local,'token_metrics.csv');save(v,'value_predictions.csv');save(a,'token_predictions.csv')
    save(log,'splits.csv');save(runs,'repeated.csv')
    np.savez_compressed(D/'models.npz',**weights)
    (D/'config.json').write_bytes(js.dumps(dict(pre=pre,plus=post,python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,orjson=js.__version__,ridge=20,logistic=10,n_splits=10,folds=5,sign_seed=138001)))
    print('models',len(weights),'tasks',v.uid.nunique(),a.uid.nunique())
if __name__=='__main__':main()

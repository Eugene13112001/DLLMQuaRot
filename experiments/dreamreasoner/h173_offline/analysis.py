"""Paired task-level inference and observational checks. Run after extract.py."""
from extract import O,save,np,pd
from scipy.special import ndtr
from scipy.stats import rankdata
rng=np.random.default_rng(17301)
read=lambda k:pd.read_csv(O/(k+'.csv.gz'))
def table(df,k):
    pd.DataFrame(df).to_csv(O/(k+'.csv'),index=False,float_format='%.12g')
def holm(tests):
    x=pd.DataFrame(tests)
    for _,d in x.groupby('family'):
        p=d.p.dropna().sort_values()
        x.loc[p.index,'holm']=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return x
tests=[];unit=[];patterns={}
def test(d,name,family,mode,contrast):
    d=d.dropna()
    n=len(d);v=d.to_numpy()
    if n<6:return
    unit.extend(dict(family=family,metric=name,mode=mode,contrast=contrast,uid=k,value=x) for k,x in d.items())
    a=v.mean();lo,hi=np.quantile(rng.choice(v,(10000,n)).mean(1),[.025,.975])
    active=v[abs(v)>1e-14];m=len(active)
    if m==0:p=1.;method='constant'
    elif m<=13:
        if m not in patterns:patterns[m]=2*((np.arange(2**m)[:,None]>>np.arange(m))&1)-1
        p=np.mean(abs(patterns[m]@active)>=abs(active.sum())-1e-12);method='exact sign flips'
    else:
        z=rng.integers(0,2,(50000,m),dtype='int8')*2-1
        p=(1+np.sum(abs(z@active)>=abs(active.sum())-1e-12))/50001;method='MC sign flips'
    tests.append(dict(family=family,metric=name,mode=mode,contrast=contrast,tasks=n,informative=m,
                      estimate=a,lo=lo,hi=hi,p=p,method=method))
def h144():
    x=read('h144_states')
    cols=['K_total','V_total','K_local','V_local','K_propagated','V_propagated','K_cross','V_cross','token_rate','rank_rms','logp_drift','common','length','masks']
    table(x.groupby(['mode','kind'])[cols].mean().join(x.groupby(['mode','kind']).size().rename('n')).reset_index(),'h144_kinds')
    g=x.set_index(['uid','input_sha','mode']).unstack('mode')
    assert len(g)==59
    rows=[]
    for c in cols[:-2]+['token','token_bf','order','order_loss']:
        d=g[c].copy()
        if c in ['token','token_bf','order','order_loss']:d=d[g.tie.sum(axis=1)==0]
        u=d.groupby(level='uid').mean()
        test(u.Q-u.K,c,'paired_cache' if c in cols[:8] else 'paired_outputs','paired','QuMix-dLLM')
        rows.append(dict(metric=c,n=len(d),tasks=len(u),QuMix=u.Q.mean(),dLLM=u.K.mean(),meanQ=d.Q.mean(),meanK=d.K.mean()))
    table(rows,'paired_contexts')
    x['imbalance']=np.log(x.K_total/x.V_total)
    # OLS on standardized measures residualized on length and number of masks.
    # Cluster sandwich covariance with CR1 correction and t reference by uid.
    from scipy.stats import t as tdist
    diag=[]
    for mode,s in x[x.tie==0].groupby('mode'):
        for what in ['total','local','propagated']:
            k='K_'+what;v='V_'+what
            w=s[[k,v,'length','masks']].copy()
            w['length']=np.log(w.length)
            w=(w-w.mean())/w.std()
            for group,predictors in [('separateK',[k]),('separateV',[v]),('combined',[k,v])]:
                X=np.column_stack([np.ones(len(w)),w[predictors+['length','masks']]])
                n,p=X.shape;bread=np.linalg.inv(X.T@X);nt=s.uid.nunique()
                for target in ['order','token','token_bf','rank_rms','token_rate','order_loss']:
                    y=s[target].to_numpy();b=bread@X.T@y
                    scores=pd.DataFrame(X*(y-X@b)[:,None]).groupby(s.uid.to_numpy()).sum().values
                    vc=bread@scores.T@scores@bread*nt/(nt-1)*(n-1)/(n-p)
                    for i,f in enumerate(predictors,1):
                        se=np.sqrt(vc[i,i]);delta=tdist.ppf(.975,nt-1)*se
                        diag.append(dict(family=group,mode=mode,predictor=f,target=target,estimate=b[i],lo=b[i]-delta,
                            hi=b[i]+delta,p=2*tdist.sf(abs(b[i]/se),nt-1),n=n,tasks=nt,corr=w[k].corr(w[v]),condition=np.linalg.cond(X)))
    table(holm(diag),'h144_associations')
    parts=[]
    for tag,a,gr in [('heads',read('h144_heads'),['mode','field','layer','head']),('layers',read('h144_heads'),['mode','field','layer'])]:
        b=a.groupby(['input_sha']+gr)[['total_sq','local_sq','propagated_sq','cross_sq','bf_sq']].sum().reset_index()
        for c in ['total','local','propagated']:b[c]=np.sqrt(b[c+'_sq']/b.bf_sq)
        b['cross']=b.cross_sq/b.bf_sq
        b=b.merge(x[['input_sha','mode','uid','kind']],validate='m:1')
        for label in [False,True]:
            groups=gr+(['kind'] if label else [])
            t=b.groupby(groups+['uid'])[['total','local','propagated','cross']].mean().groupby(groups).mean().reset_index()
            table(t,'h144_'+tag+('_by_kind' if label else '_overall'))
    for mode,s in x.groupby('mode'):
        print(mode,'r total',s.K_total.corr(s.V_total),'prop',s.K_propagated.corr(s.V_propagated))
def h168():
    s=read('h168_states');a=read('h168_patches')
    cols=['abs_dm','abs_dtrue','abs_dconf','gain_margin','gain_true','gain_conf','dm','dtrue','dconf','flip','threshold','fixed_competitors','correct_change','bf_change']
    rows=[];sens=[];layers=[]
    for scope,ss in [('original',s),('unique',s.drop_duplicates('state'))]:
        u=a[a.id.isin(ss.id)&a.patch.str.startswith('prefix')].copy()
        u['channel']=u.patch.map({'prefix_keys':'K','prefix_values':'V'})
        g=u.groupby(['id','uid','mode','role','channel'])[cols].mean().reset_index()
        for (m,ch,r),d in u.groupby(['mode','channel','role']):
            rows.append(dict(scope=scope,mode=m,channel=ch,role=r,states=d.id.nunique(),tasks=d.uid.nunique(),patches=len(d),
                flips=d.flip.sum(),fixed=(d.correct_change>0).sum(),spoiled=(d.correct_change<0).sum(),
                ever_fixed=d[d.correct_change>0].id.nunique(),ever_changed=d[d.flip>0].id.nunique(),
                affected_tasks=d[d.flip>0].uid.nunique(),threshold=d.threshold.sum()))
        if scope=='original':continue
        table(g,'h168_state_means')
        table(ss.groupby(['mode','role'])[['timing','token','group_change','qnow','bnow']].sum().reset_index(),'h168_baseline')
        table(u[u.flip==1].merge(ss[['id','equation','target','qtop','btop','qm','bm','qnow','bnow']],on='id',validate='m:1'),'h168_flips')
        for m,t in g.groupby('mode'):
            for tag,sel in [('all',ss),('no_ties',ss[ss.qm!=0]),('no_two_tasks',ss[~ss.uid.isin(['aime/2057','aime/70'])]),
                            ('native',ss[ss.qnow==1]),('error',ss[ss.role=='E']),('control',ss[ss.role=='C'])]:
                sub=t[t.id.isin(sel.id)]
                mean=sub.groupby(['uid','channel'])[cols].mean().unstack()
                for c in cols:
                    w=mean[c].dropna();diff=w.K-w.V
                    sens.append(dict(scope=tag,mode=m,metric=c,states=sub.id.nunique(),tasks=len(w),K=w.K.mean(),V=w.V.mean(),
                                     delta=diff.mean(),positive=(diff>1e-14).sum(),negative=(diff< -1e-14).sum()))
                    family='main' if c in ['abs_dm','abs_dtrue','abs_dconf'] else 'secondary'
                    test(diff,c,('direct_'+family if tag=='all' else 'sensitivity_'+tag),m,'K-V')
            for ch,dd in t.groupby('channel'):
                for c in cols:
                    w=dd.groupby(['uid','role'])[c].mean().unstack().dropna()
                    test(w.E-w.C,c,'case_control',m,ch+' errors-controls')
            for c in cols:
                w=t.groupby(['uid','role','channel'])[c].mean().unstack().dropna()
                d=(w.K-w.V).unstack().dropna()
                test(d.E-d.C,c,'interaction',m,'K-V errors-controls')
            for l,b in u[u['mode']==m].groupby('layer'):
                for c in cols:
                    w=b.groupby(['uid','channel'])[c].mean().unstack().dropna()
                    layers.append(dict(mode=m,layer=l,metric=c,K=w.K.mean(),V=w.V.mean(),delta=(w.K-w.V).mean()))
                    if c in ['abs_dm','abs_dtrue','abs_dconf']:test(w.K-w.V,c,'layers',m,'K-V layer '+str(l))
        # Descriptive overview of the six non-cache control interventions as well.
        full=a[a.id.isin(ss.id)]
        table(full.groupby(['mode','patch','uid'])[cols].mean().groupby(['mode','patch']).mean().reset_index(),'all_patches')
        table(full.groupby(['mode','patch','layer','uid'])[cols].mean().groupby(['mode','patch','layer']).mean().reset_index(),'all_layers')
        # Per state, was the correct digit recovered by some patch of each type?
        b=u.assign(hit=u.correct_change.gt(0)).groupby(['id','channel']).hit.max().unstack()
        table(ss.merge(b.reset_index(),on='id',validate='1:1'),'h168_unique')
    table(sens,'h168_contrasts');table(rows,'h168_events');table(layers,'h168_per_layer')
def h172():
    a=read('h172_tasks')
    rows=[]
    for (src,scope,mode),d in a.groupby(['src','scope','mode']):
        b=d.groupby('uid')[['n','order','token','joint']].sum()
        t=b.to_numpy();n=len(b)
        def phi(t):
            r,x,y,xy=t.T
            with np.errstate(divide='ignore',invalid='ignore'):
                return (r*xy-x*y)/np.sqrt(r.astype(float) * 0+x.astype(float)*y*(r-x)*(r-y))
        row=dict(src=src,scope=scope,mode=mode,tasks=n,**b.sum().to_dict(),phi=phi(t.sum(0)))
        if n>=8:
            w=rng.multinomial(n,[1/n]*n,10000)
            v=phi(w@t);v=v[np.isfinite(v)]
            if len(v)>9000 and v.std()>0:
                row['lo'],row['hi']=np.quantile(v,[.025,.975])
                row['p']=2*ndtr(-abs(row['phi']/v.std(ddof=1)))
        rows.append(dict(**row,family='context'))
    table(holm(rows),'h172_background')
if __name__=='__main__':
    h144();h168();h172()
    tab=holm(tests);table(tab,'tests');save(unit,'task_effects')
    print(tab.query("family=='direct_main'").round(5).to_string(index=False))

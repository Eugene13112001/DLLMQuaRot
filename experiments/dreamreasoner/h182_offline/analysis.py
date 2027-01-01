"""One observation per task within quantizer. Exploratory inference."""
from audit import *
from scipy.stats import spearmanr, binomtest
rng=np.random.default_rng(182001)
tests=[]
def holm(a):
    p=a.p.to_numpy()
    idx=np.argsort(p)
    out=np.zeros(len(p))
    out[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    a['holm']=out
    return a
def paired(family,m,label,r):
    v=np.asarray(r,float)
    n=len(v)
    sums=[]
    draws=[]
    for _ in range(40):
        sums.extend((rng.choice([-1,1],(500,n))*v).mean(axis=1))
        draws.extend(rng.choice(v,(250,n)).mean(axis=1))
    p=(1+sum(abs(np.array(sums))>=abs(v.mean())-1e-12))/20001
    lo,hi=np.percentile(draws,[2.5,97.5])
    tests.append(dict(family=family,mode=m,endpoint=label,n=n,effect=v.mean(),lo=lo,hi=hi,p=p))
def strat(a,m,endpoint,features):
    # Residualize both exposure and endpoint within domain x latest observed depth.
    # Permute binary outcomes within strata. All features use the same draws.
    gs=[]
    for _,g in a.groupby(['domain','latest']):
        if g[endpoint].nunique()==2:gs.append(g)
    if not gs:return
    g=pd.concat(gs)
    x=g[features].to_numpy(float)
    y=g[endpoint].to_numpy(float)
    xc=x-g.groupby(['domain','latest'])[features].transform('mean').to_numpy()
    yc=y-g.groupby(['domain','latest'])[endpoint].transform('mean').to_numpy()
    den=yc@yc
    diff=yc@xc/den
    null=np.empty((20000,len(diff)))
    for i in range(0,len(null),500):
        perm=np.empty((500,len(y)))
        s=0
        for group in gs:
            n=len(group)
            perm[:,s:s+n]=rng.permuted(np.broadcast_to(yc[s:s+n],(500,n)),axis=1)
            s+=n
        null[i:i+500]=perm@xc/den
    for j,f in enumerate(features):
        # HC1 for binary indicator with stratum fixed effects
        u=xc[:,j]-diff[j]*yc
        se=np.linalg.norm(yc*u)/den*np.sqrt(len(y)/(len(y)-len(gs)-1))
        tests.append(dict(family='trace',mode=m,endpoint=endpoint+'_'+f,n=len(g),
           effect=diff[j],lo=diff[j]-1.96*se,hi=diff[j]+1.96*se,
           p=(1+sum(abs(null[:,j])>=abs(diff[j])-1e-12))/20001))
def local(a):
    stats=[]
    for subset,x in [('all',a),('strict',a[(a.reference_tie==0)&(a.tie==0)])]:
        for (case,m),g in x.groupby(['case','mode']):
            fixed=(g.g<0)
            pred=(g.additive<0)
            real=g.adaptive_flip.astype(bool)
            err=(g.interaction).abs()
            simple=g['shift'].abs()
            stats.append(dict(sample=subset,case=case,mode=m,n=len(g),tasks=g.uid.nunique(),
              abs_k=g.dk.abs().mean(),abs_v=g.dv.abs().mean(),
              k_bigger=(g.dk.abs()>g.dv.abs()).mean(),opposed=(g.dk*g.dv<0).mean(),
              mae=err.mean(),mae_zero=simple.mean(),rho=spearmanr(g.dk+g.dv,g['shift']).statistic,
              actual=sum(real),third=sum(g.third),fixed_cross=sum(fixed),
              fixed_sign_accuracy=(pred==fixed).mean(),sign_vs_actual=(pred==real).mean(),
              actual_missed_by_exact_pair=sum(real & ~fixed),false_cross=sum(fixed & ~real),
              changed_tokens=sum(g.changed_tokens),prior_vs_actual=((g.f<0)==real).mean()))
            if subset=='all':
                for label,v in [('absK_minus_absV',g.dk.abs()-g.dv.abs()),
                    ('mae_gain',simple-err),
                    ('accuracy_gain',(pred==real).astype(int)-((g.f<0)==real).astype(int))]:
                    paired('local',m,case+'_'+label,v.groupby(g.uid).mean())
    pd.DataFrame(stats).to_csv(O/'local.csv',index=False)
    # Follow-up contrasts on the very same inputs, including a tie sensitivity analysis.
    for (case,sub) in a.groupby('case'):
        mat=sub.set_index(['uid','state','mode'])
        diff=(mat.dk.abs()-mat.dv.abs()).unstack('mode')
        strict=(mat.reference_tie.eq(0)&mat.tie.eq(0)).unstack('mode').all(axis=1)
        for sample,d in [('all',diff),('strict',diff[strict])]:
            paired('followup','QK',case+'_'+sample,(d.Q-d.K).groupby(level='uid').mean())
def trace(a):
    x=a.query('case=="A" and mode==origin').copy()
    tr=pd.read_csv('out/h149_offline/traces.csv').rename(columns={'quant':'mode','sha256':'source_sha','native':'correct'})
    t=x.merge(tr,on=['source_sha','uid','mode','tag'],validate='m:1')
    assert len(t)==1674
    t['eligible']=(t.complete==1)&(t.primary==1)&t.grade_conflict.eq(False)&t.conditional.eq(False)&t.correct.notna()
    write(t,'joined_traces')
    t=t[t.eligible].copy()
    t['lossK']=-t.dk
    t['lossV']=-t.dv
    t['lossKV']=-t['shift']
    t['absK']=t.dk.abs()
    t['absV']=t.dv.abs()
    t['residual']=t.interaction.abs()
    t['flip']=t.native_flip
    features='lossK lossV lossKV absK absV residual flip'.split()
    assert t.groupby(['uid','mode']).tag.nunique().max()==1
    s=t.groupby(['uid','mode','domain','tag'],as_index=False).agg(
        latest=('depth','max'),contexts=('job','size'),correct=('correct','first'),h17=('h17','first'),
        **{v:(v,'mean') for v in features})
    s['wrong']=1-s.correct
    s['change']=s.h17-s.correct
    s['fix']=s.h17
    s['harm']=1-s.h17
    s.to_csv(O/'graded_tasks.csv',index=False)
    s.groupby(['mode','correct','h17'],dropna=False).agg(n=('tag','size'),**{v:(v,'mean') for v in features}).to_csv(O/'groups.csv')
    for m,g in s.groupby('mode'):
        strat(g,m,'wrong',features)
        strat(g[g.correct==0].dropna(subset=['h17']),m,'fix',features)
        strat(g[g.correct==1].dropna(subset=['h17']),m,'harm',features)
    q=s[s['mode']=='Q'].set_index('uid')
    k=s[s['mode']=='K'].set_index('uid')
    both=q.join(k,how='inner',lsuffix='_Q',rsuffix='_K')
    both.to_csv(O/'task_pairs.csv')
    for y in ['wrong','change']:
        v=both[y+'_Q']-both[y+'_K']
        v=v[v.notna()&(v!=0)]
        for f in features:
            paired('matched','QK',y+'_'+f,(both[f+'_Q']-both[f+'_K']).loc[v.index]*np.sign(v))
def branches():
    a=pd.read_csv('out/h168_final/states.csv')
    assert len(a)==88 and a.groupby('state')[list('ABCD')].nunique().max().max()==1
    x=pd.read_csv(H/'inputs168.csv.gz')
    y=x.merge(a[['id','uid','mode','role','state',*'ABCD','AB_same','AD_same','BC_same']],on=['id','uid','role','mode','state'],validate='1:1')
    assert len(y)==78
    y['Kpatch']=y.M_k-y.M_base
    y['Vpatch']=y.M_v-y.M_base
    y['BFpatch']=y.M_target-y.M_base
    y['delta']=y.B-y.A
    y.to_csv(O/'branches.csv',index=False)
    y.groupby(['mode','role','delta']).agg(n=('id','size'),uids=('uid','nunique'),
         K=('Kpatch','mean'),V=('Vpatch','mean'),bf=('BFpatch','mean')).to_csv(O/'branch_means.csv')
    for m in ['Q','K','both']:
        g=y if m=='both' else y[y['mode']==m]
        for pair in ['AB','AD','DB','AC']:
            u=g[pair[1]]-g[pair[0]]
            v=u.groupby(g.uid).mean()
            nz=v[v!=0]
            tests.append(dict(family='branch',mode=m,endpoint=pair,n=len(v),effect=v.mean(),
                plus=int((u>0).sum()),minus=int((u<0).sum()),pos_uid=int((nz>0).sum()),neg_uid=int((nz<0).sum()),
                p=binomtest(sum(nz>0),len(nz)).pvalue if len(nz) else 1))
        # Is higher patch response on errors associated with improved final accuracy?
        e=g[g.role=='E'].groupby('uid')[['Kpatch','Vpatch','BFpatch','delta']].mean()
        for f in ['Kpatch','Vpatch','BFpatch']:
            u=e[f].to_numpy()
            v=e.delta.to_numpy()
            corr=spearmanr(u,v).statistic
            z=pd.Series(u).rank().to_numpy()
            w=pd.Series(v).rank().to_numpy()
            z=z-z.mean()
            w=w-w.mean()
            null=rng.permuted(np.broadcast_to(w,(20000,len(w))),axis=1)@z
            tests.append(dict(family='branch',mode=m,endpoint=f,n=len(e),effect=corr,
               p=(1+sum(abs(null)>=abs(w@z)-1e-12))/20001))
def rollouts():
    r=pd.read_csv(O/'one_shot.csv.gz')
    iv=pd.read_csv(W/'inventory.csv').set_index('key')
    gr=pd.read_csv('out/h176_after/traces.csv.gz')
    grades=gr[gr.ambiguous==0].set_index('sha').grade
    r['sha']=r.donor.map(iv.sha)
    r['score']=r.sha.map(grades)
    history=pd.read_csv('out/h149_offline/traces.csv')
    history=history[history.grade_conflict.eq(False)&history.conditional.eq(False)&history.complete.eq(1)]
    fallback=r.sha.map(history.set_index('sha256').native.to_dict())
    shared=r.score.notna()&fallback.notna()
    assert r.loc[shared,'score'].eq(fallback[shared]).all()
    r['score']=r.score.fillna(fallback)
    ids=r[(r.arm=='B')&r.ready&(r.kind!='same')].input_id
    r[r.input_id.isin(ids)].to_csv(O/'observed_actions.csv',index=False)
    rows=[]
    for name,q in [('all',r),('different',r[r.kind!='same']),('Pure',r[r.kind=='Pure']),('Mixed',r[r.kind=='Mixed'])]:
        for m,g in q.groupby('mode'):
            for arms in ['AB','B','ABCD']:
                z=g[g.arm.isin(list(arms))]
                rows.append(dict(sample=name,mode=m,arms=arms,states=z.input_id.nunique(),slots=len(z),
                    complete_slots=z.ready.sum(),conflict_slots=z.conflict.sum(),ready_jobs=z[z.ready].job.nunique(),
                    new_jobs=z[~z.ready].job.nunique(),paired_ready=int(z.groupby('input_id').ready.all().sum())))
    pd.DataFrame(rows).to_csv(O/'rollout_counts.csv',index=False)
if __name__=='__main__':
    a=pd.read_csv(O/'contrasts.csv.gz')
    local(a)
    trace(a)
    branches()
    rollouts()
    df=pd.DataFrame(tests)
    result=pd.concat([holm(g.copy()) for _,g in df.groupby('family')])
    result.to_csv(O/'tests.csv',index=False)
    print(result.groupby('family').holm.agg(['size','min']))
    print(result[result.holm<.05].round(5).to_string(index=False))

"""H127. Run with python -B out/h127_offline/analysis.py in repository root."""
from pathlib import Path
import hashlib, json, gzip, platform,sys
import numpy as np, pandas as pd, scipy, orjson,tokenizers
from scipy.special import expit
from scipy.optimize import minimize,linear_sum_assignment
from scipy.stats import rankdata
D=Path('out/h127_offline'); D.mkdir(exist_ok=True,parents=True)
inputs={}
def path(h,f):
    p=Path('out')/h/f
    dig=hashlib.sha256(p.read_bytes()).hexdigest()
    if h in ['h123_offline','h126_offline']:
        manifest={s[66:]:s[:64] for s in (p.parents[len(Path(f).parts)-1]/'SHA256.txt').read_text().splitlines()}
        assert manifest[f]==dig
    inputs[p.as_posix()]=dig
    return p
def read(h,f):return pd.read_csv(path(h,f),low_memory=False)
def save(x,f):
    if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
    x.to_csv(D/f,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
H='h123_offline'
d=read(H,'input/branches.csv.gz')
obs=read(H,'results/observed.csv.gz')
d=d.merge(read(H,'results/path_audit.csv.gz')[['id','exact']],on='id',how='left',validate='1:1')
assert len(d)==3586 and d.id.is_unique
blocks={(x['key'],x['n']):x['steps'] for x in map(orjson.loads,gzip.open(path(H,'input/blocks.jsonl.gz')))}
dec=tokenizers.Tokenizer.from_file(str(path('h100_offline','tokenizer.json')))
def changes(r):
    l,rhs=blocks[r.left,r.ln],blocks[r.right,r.rn]
    a,b=r.A,r.B
    h,t,p,c,w,_=l[0]
    assert l[0][:3]==rhs[0][:3] and c==[a] and rhs[0][3]==[b]
    init=dict(zip(h,t)); other=set(h)-{a,b}
    def values(steps):
        final={k:v for m,y,_,z,vv,_ in steps for k,v in zip(z,vv)}
        assert set(final)==set(h)
        nxt=dict(zip(*steps[1][:2]))
        return final,nxt
    L,nL=values(l);R,nR=values(rhs)
    assert L[a]==init[a] and R[b]==init[b]
    return dict(a0=init[a],a1=R[a],b0=init[b],b1=L[b],ra=int(R[a]!=init[a]),rb=int(L[b]!=init[b]),
        next_a=int(nR[a]!=init[a]),next_b=int(nL[b]!=init[b]),
        third_n=sum(L[k]!=R[k] for k in other),shock_n=sum(nL[k]!=nR[k] for k in other),
        third=int(any(L[k]!=R[k] for k in other)),shock=int(any(nL[k]!=nR[k] for k in other)),
        conf_diff=np.mean([rhs[1][2][rhs[1][0].index(k)]-l[1][2][l[1][0].index(k)] for k in sorted(other)]) if other else np.nan)
x=d[d.source.isin(['historical','H104','H94','secondary'])].copy()
x=pd.concat([x,pd.DataFrame([changes(r) for r in x.itertuples()],index=x.index)],axis=1)
assert x.id.equals(obs.id) and (x.ra.to_numpy()==obs.revision_B.to_numpy()).all() and (x.rb.to_numpy()==obs.revision_A.to_numpy()).all()
for k in ('a0','a1','b0','b1'): x[k+'_text']=x[k].map(lambda v:repr(dec.decode([v],skip_special_tokens=False)))
x['outcome']=x.delta.map({1:'gain',-1:'harm',0:'tie'}).fillna('ungraded')
x['pattern']=(2*x.ra+x.rb).map({0:'stable',1:'only_b',2:'only_a',3:'both'})
x['any_flip']=x.delta.abs()
x['b_bf']=x.ref.eq('B').astype(int)
x['asym']=x.ra-x.rb
x['digit']=x.E_digita-x.E_digitb
x['log_depth']=x.depth
x['p_gap']=x.gap
x['instability']=x.changes0-x.changes1
x['operator']=x.E_opa-x.E_opb
x['wait_a']=obs.B_wait.to_numpy()
x['wait_b']=obs.A_wait.to_numpy()
x['diff_wait']=x.wait_a-x.wait_b
x['fold']=x.uid.map(lambda s:int(hashlib.sha256(('H125-1|'+s).encode()).hexdigest(),16)%5)
# Independent task folds, opposite quantizer. Neither grade nor BF agreement is a feature.
train=read('h126_offline','leader.csv.gz')
assert len(train)==20634 and (train.deferred==1).all()
train['fold']=train.uid.map(lambda s:int(hashlib.sha256(('H125-1|'+s).encode()).hexdigest(),16)%5)
train['freq']=train.changes/train.age.clip(lower=1)
feat='p mean std masks step pos dp last_flip freq'.split()
Z=train[feat].values
T=x['top mean std masks step A dp0 last0 changes0'.split()].values
assert np.isfinite(Z).all() and np.isfinite(T).all()
model=[]
for q in ['Q','K']:
    for f in range(5):
        fit=(train['mode']!=q)&(train.fold!=f)
        test=(x['mode']==q)&(x.fold==f)
        assert not set(train.uid[fit])&set(x.uid[test])
        m=Z[fit].mean(0);s=Z[fit].std(0)
        def transform(z):return np.c_[np.ones(len(z)),(z-m)/s]
        X=transform(Z[fit]);y=train.revised.values[fit]
        def fun(w):
            z=X@w
            return (np.logaddexp(0,z)-y*z).sum()+5*w[1:]@w[1:],X.T@(expit(z)-y)+10*np.r_[0,w[1:]]
        opt=minimize(fun,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-12})
        assert opt.success
        x.loc[test,'risk']=expit(transform(T[test])@opt.x)
        model.append(dict(target=q,fold=f,features=feat,n=int(fit.sum()),mean=m.tolist(),std=s.tolist(),coef=opt.x.tolist()))
(D/'risk_models.json').write_text(json.dumps(model,indent=2))
h=read('h126_offline','answer_detail.csv').query("route=='cross'").rename(columns={'risk':'hidden_risk'})
x=x.merge(h[['fid','hidden_risk','delayedA','aligned']],on='fid',how='left',validate='m:1')
hist=x[x.source=='historical']
main=hist[hist.primary&hist.delta.notna()]
print('Coverage',len(main),main.uid.nunique(),len(h),len(main.dropna(subset=['hidden_risk'])))
print('revisions mismatch',sum(main.ra.ne(main.delayedA)&main.delayedA.notna()))
assert main.fid.is_unique
aux=read('h123a_analysis','forks.csv')
cf=x[x.source=='H94'].merge(aux,on=['fid','uid','mode','kind','ref'],suffixes=['_pos',''],validate='1:1')
assert len(cf)==37 and cf.goldA.eq(cf.A).all() and cf.goldB.eq(cf.B).all()
assert cf.forced_C.eq(cf.ra).all() and cf.forced_E.eq(cf.rb).all()
assert np.all(cf.delta==cf['B-C']+cf['C-E']+cf['E-A'])
save(cf,'four_arms.csv')
save(x,'forks.csv.gz')
save(d,'all_contrasts.csv.gz')
print('OK')

assert (main.ra==main.delayedA).sum()==500
assert main.kind.eq('Pure').equals((main.agree_A==1)&(main.agree_B==1))
u=read('h126_offline','answer.csv.gz')
hidden=x[x.id.isin(u.id)].copy()
assert len(hidden)==516 and hidden.delayedA.eq(hidden.ra).all()
assert hidden.delta.notna().all()
hidden=hidden[hidden.aligned.eq(True)]
assert len(hidden)==479
best=hist.dropna(subset=['delta']).sort_values(['primary','exact','single','clean','id'],ascending=[False,False,False,False,True]).drop_duplicates('fid')
def split(g):
    yield 'all','all',g
    for v,z in g.groupby('kind'):yield 'all',v,z
    for v,z in g.groupby('mode'):
        yield v,'all',z
        for k,r in z.groupby('kind'):yield v,k,r
def auc(y,s):
    y=np.asarray(y,dtype=bool);n=y.sum()
    return (rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan
def describe(z):
    w=z.dropna(subset=['delta']);t=w[w.any_flip==1]
    return dict(n=len(z),tasks=z.uid.nunique(),states=z.fid.nunique(),graded=len(w),gains=(w.delta>0).sum(),harms=(w.delta<0).sum(),ties=(w.delta==0).sum(),
        net=w.delta.sum(),rate=w.any_flip.mean(),rev_a=z.ra.sum(),rev_b=z.rb.sum(),risk=z.risk.mean(),both_ok=(w.goldA*w.goldB).sum(),
        persist=z.persist128.sum(),observed=z.persist128.count(),persist_rate=z.persist128.mean(),other_changes=z.third.sum(),
        exact=z.exact.sum(),single=z.single.sum(),risk_auc=auc(w.ra,w.risk),sign_auc=auc(t.delta>0,t.risk),flip_auc=auc(w.any_flip,w.risk))
samples={'primary':main,'exact':main[main.exact.eq(True)],'no_more':main[main.no_followup],
 'strict':main[main.exact.eq(True)&main.single.eq(1)],'bf_b':main[main.b_bf==1],
 'clean':main[main.clean==1],'best':best,'all_hist':hist,'ungraded':hist[hist.delta.isna()],
 'H104':x[x.source=='H104'],'other':x[x.source=='secondary'],'H123A':cf,'H123A_BF':cf[cf.ref=='B'],
 'outside37':main[~main.fid.isin(cf.fid)],'outside_tasks':main[~main.uid.isin(cf.uid)],'hidden':hidden}
rows=[];strata=[]
for name,v in samples.items():
    for q,k,z in split(v):
        rows.append(dict(sample=name,q=q,kind=k,**describe(z)))
        for pat,g in z.groupby('pattern'):
            strata.append(dict(sample=name,q=q,kind=k,pattern=pat,**describe(g)))
save(rows,'coverage.csv');save(strata,'patterns.csv')
save([dict(q=q,kind=k,outcome=w,**describe(z),A=z.A.sum(),B=z.B.sum(),C=z.C.sum(),E=z.E.sum(),recover_A_by_E=(z['E-A']==1).sum(),recover_B_by_C=(z['B-C']==-1).sum(),
    BC=z['B-C'].sum(),CE=z['C-E'].sum(),EA=z['E-A'].sum(),CE_flips=z['C-E'].abs().sum())
    for q,k,g in split(cf) for w,z in g.groupby('outcome')],'mechanism.csv')
rep=hist.dropna(subset=['delta']).groupby('fid').agg(uid=('uid','first'),mode=('mode','first'),kind=('kind','first'),rows=('id','size'),min_delta=('delta','min'),max_delta=('delta','max'),ra_variants=('ra','nunique'),rb_variants=('rb','nunique'),third_variants=('third','nunique'),pers_variants=('persist128','nunique')).reset_index()
save(rep,'repeats.csv')
save(main.groupby(['mode','kind','policy_left','policy_right','pattern','exact','outcome'],dropna=False).size().reset_index(name='n'),'policies.csv')
save([dict(q=q,kind=k,changed_a=i,third=j,**describe(z)) for q,k,g in split(main) for (i,j),z in g.groupby(['ra','third'])],'propagation.csv')
save([dict(q=q,kind=k,agree_a=i,agree_b=j,pattern=p,**describe(z)) for q,k,g in split(main) for (i,j,p),z in g.groupby(['agree_A','agree_B','pattern'],dropna=False)],'agreement.csv')
save([dict(q=q,kind=k,decile=i,**describe(z)) for q,k,g in split(main) for i,z in g.groupby((10*g.risk).astype(int))],'calibration.csv')
save([dict(q=q,kind=k,auc_hidden=auc(z.ra,z.hidden_risk),auc_sign_hidden=auc(z.delta[z.any_flip==1]>0,z.hidden_risk[z.any_flip==1]),**describe(z)) for q,k,z in split(hidden)],'hidden_check.csv')
# Pair without replacement, maximizing count, then minimizing total absolute distance.
def match(v,design,score,cal,extra):
    if design=='side':a,b=v.pattern.eq('only_b'),v.pattern.eq('only_a')
    if design=='spread':a,b=v.ra.eq(1),v.ra.eq(0)
    if design=='direction':a,b=v.delta.eq(1),v.delta.eq(-1)
    if design=='impact':a,b=v.any_flip.eq(1),v.any_flip.eq(0)
    if design=='asymmetric':a,b=v.pattern.eq('only_b'),v.pattern.eq('only_a')
    g=v[a|b].copy()
    g['leftarm']=a[a|b]
    group=['mode','kind']+(['ra'] if design in ['direction','impact'] else [])+extra
    pairs=[]
    for _,z in g.sort_values('id').groupby(group):
        l=z[z.leftarm];r=z[~z.leftarm]
        if len(l)*len(r)==0:continue
        cost=abs(l[score].to_numpy()[:,None]-r[score].to_numpy())
        i,j=linear_sum_assignment(np.where(cost<=cal,cost,1e6))
        pairs.extend((l.index[ii],r.index[jj]) for ii,jj in zip(i,j) if cost[ii,jj]<=cal)
    return pairs
rng=np.random.default_rng(12701)
uids=np.sort(x.uid.unique());N=len(uids)
R=20000
mult=rng.multinomial(N,np.repeat(1/N,N),size=R).astype(float)
# Both quantizers stay together. Resample task IDs with fixed matching weights.
def compare(l,r,col):
    ok=l[col].notna().values & r[col].notna().values
    l,r=l[ok],r[ok]
    if not len(l):return dict(n=0)
    def vec(y):
        i=np.searchsorted(uids,y.uid)
        return np.bincount(i,minlength=N),np.bincount(i,y[col].values,minlength=N)
    a,b=vec(l);c,e=vec(r)
    keep=(a+c)>0
    m=mult[:,keep]
    obs=(b.sum()-e.sum())/len(l)
    with np.errstate(invalid='ignore'):
        dist=m@b[keep]/(m@a[keep])-m@e[keep]/(m@c[keep])
    dist=dist[np.isfinite(dist)]
    informative=(abs((b-a*l[col].mean())-(e-c*r[col].mean()))>1e-10).sum()
    lo,hi=np.quantile(dist,[.025,.975])
    p=(1+np.sum(abs(dist-obs)>=abs(obs)-1e-12))/(1+len(dist))
    return dict(n=len(l),tasks=keep.sum(),informative=informative,L=l[col].mean(),R=r[col].mean(),delta=obs,lo=lo if keep.sum()>=10 else None,hi=hi if keep.sum()>=10 else None,
        p=p if informative>=10 and keep.sum()>=15 else None)
pairs=[];tests=[];balance=[]
spec=[('primary',main,'risk',.05,[]),('exact',samples['exact'],'risk',.05,[]),('strict_cal',main,'risk',.02,[]),
 ('same_policy',main,'risk',.05,['policy_left','policy_right']),('outside37',samples['outside37'],'risk',.05,[]),
 ('outside_tasks',samples['outside_tasks'],'risk',.05,[]),('best',best,'risk',.05,[]),('same_task',main,'risk',.05,['uid']),
 ('hidden',hidden,'hidden_risk',.05,[]),('H123A',cf,'risk',.05,[]),('bf_b',samples['bf_b'],'risk',.05,[])]
targets={'side':['delta','any_flip','persist128','third'],'spread':['third','persist128','any_flip','delta'],
    'direction':['rb','shock','third','persist128','conf_diff','digit','operator','log_depth','p_gap','instability','b_bf'],
    'impact':['rb','shock','third','persist128','conf_diff','digit','operator','log_depth','p_gap','instability','b_bf']}
for scope,v,score,cal,extra in spec:
    for design,cols in targets.items():
        w=match(v,design,score,cal,extra)
        if not w:continue
        L=v.loc[[i for i,j in w]].reset_index(drop=True);R0=v.loc[[j for i,j in w]].reset_index(drop=True)
        assert L.id.is_unique and R0.id.is_unique and not set(L.id)&set(R0.id)
        assert L['mode'].equals(R0['mode']) and L.kind.equals(R0.kind)
        meta=dict(scope=scope,design=design)
        for i in L.index:
            pairs.append(dict(**meta,L=L.at[i,'id'],R=R0.at[i,'id'],score=score,dist=abs(L.at[i,score]-R0.at[i,score]),mode=L.at[i,'mode'],kind=L.at[i,'kind']))
        for q,k,l in split(L):
            r=R0.loc[l.index]
            common=dict(**meta,q=q,kind=k)
            balance.append(dict(**common,n=len(l),riskL=l[score].mean(),riskR=r[score].mean(),max_gap=abs(l[score]-r[score]).max(),
                gainL=(l.delta==1).sum(),lossL=(l.delta==-1).sum(),gainR=(r.delta==1).sum(),lossR=(r.delta==-1).sum(),same_uid=l.uid.eq(r.uid).sum(),same_policy=(l.policy_left.eq(r.policy_left)&l.policy_right.eq(r.policy_right)).sum()))
            for var in cols:tests.append(dict(**common,var=var,**compare(l,r,var)))
def holm(t):
    ind=t[t.scope.eq('primary')&t.q.eq('all')&t.kind.eq('all')].sort_values('p').index
    assert len(ind)==30
    t.loc[ind,'holm30']=np.minimum(1,np.maximum.accumulate(t.loc[ind,'p'].fillna(1)*np.arange(30,0,-1))).where(t.loc[ind,'p'].notna())
    return t
save(pairs,'matches.csv');save(balance,'balance.csv')
results=holm(pd.DataFrame(tests))
save(results,'matched_tests.csv')
save(results.query("scope=='primary' and q=='all' and kind=='all'"),'summary.csv')
(D/'validation.json').write_text(json.dumps(dict(inputs=inputs,python=sys.version,scipy=scipy.__version__,pandas=pd.__version__,numpy=np.__version__,seed=12701,bootstrap=R,
    comparisons=len(d),recomputed=len(x),unforced=len(hist),main=len(main),best=len(best),tasks=main.uid.nunique(),h123a=len(cf),hidden=len(hidden),models=len(model)),indent=2))
print('H127 verified',len(pairs),len(results))

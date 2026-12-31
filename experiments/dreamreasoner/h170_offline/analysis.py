"""Paired confidence, task outcomes and archived K/V substitutions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import pandas as pd,numpy as np,zipfile,orjson as js,hashlib
from pathlib import Path
from scipy.stats import t as student,binomtest
R=Path.cwd()/'out';O=R/'h170_offline'
def read(n):return pd.read_csv(O/(n+'.csv.gz'))
def save(df,n):pd.DataFrame(df).to_csv(O/(n+'.csv'),index=False,float_format='%.12g')
def adj(a):
    t=pd.DataFrame(a)
    for k,g in t.groupby('family'):
        p=g.p.dropna().sort_values()
        t.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    return t
rng=np.random.default_rng(17001)
tests=[];details=[];models=[]
def test(family,name,x):
    x=pd.Series(x).dropna()
    if not len(x):return
    z=x.to_numpy(float);w=z[z!=0];obs=abs(z.sum())
    if obs<1e-12:p=1.
    elif len(w)<=19:
        v=np.zeros(1)
        for t in w:v=np.r_[v+t,v-t]
        p=np.mean(abs(v)>=obs-1e-12)
    else:
        p=(1+sum(np.count_nonzero(abs((rng.integers(2,size=(500,len(w)))*2-1)@w)>=obs-1e-12) for _ in range(100)))/50001
    ci=np.quantile(rng.choice(z,(10000,len(z))).mean(1),[.025,.975]) if len(w)>=2 else [np.nan]*2
    tests.append(dict(family=family,name=name,n=len(z),positive=sum(z>0),negative=sum(z<0),mean=z.mean(),lo=ci[0],hi=ci[1],p=p))
    details.extend(dict(name=name,family=family,uid=k,value=v) for k,v in x.items())
def pair(df):
    assert not df.duplicated(['mode','uid']).any()
    return df[df['mode']=='Q'].set_index('uid').join(df[df['mode']=='K'].set_index('uid'),lsuffix='_Q',rsuffix='_K',how='inner')
def contrast(df,cols,family,name,modes=True):
    a=pair(df)
    for f in cols:
        x=a[f+'_Q'];y=a[f+'_K']
        if modes:
            test(family,name+'_'+f+'_Q',x);test(family,name+'_'+f+'_K',y)
        test(family,name+'_'+f+'_Q-K',x-y)
def conf(a):
    a=a.copy()
    for col,name in [('d','shift'),('net90','threshold'),('l1','absolute'),('changed','flip')]:
        a[name]=100*a[col]/a.n
    a['same']=100*a.same_d/(a.n-a.changed)
    a['same90']=100*(a.same_up-a.same_down)/a.n
    return a
s=conf(read('traces'))
assert len(s)==2329 and s.steps.sum()==1028936
save(s.groupby(['src','mode'])[['n','steps','d','l1','up','down','same_up','same_down','changed','forced_q','forced_b','total_q','total_b']].sum().reset_index(),'inventory')
h=s.query("src=='H35'").copy()
h['width']=(h.total_q-h.total_b)/h.steps
h['forced']=100*(h.forced_q-h.forced_b)/h.steps
contrast(h,['shift','threshold','same','same90','absolute','flip','width','forced'],'full','H35')
c=conf(read('common'))
assert len(c)==226 and (pair(c).n_Q==pair(c).n_K).all()
contrast(c,['shift','threshold','absolute','flip'],'identical','common')
for src,g in s.groupby('src'):
    a=g.groupby(['mode','uid'])[['shift','absolute','flip','threshold']].mean().reset_index()
    if src!='H35':contrast(a,['shift','absolute','flip'],'secondary',src)
w=conf(read('segments'))
for k,g in w[w.src=='H35'].groupby('segment'):
    contrast(g,['shift','threshold'],'windows',k)
dp=read('depth')
summary=[]
for (lo,hi),g in dp.groupby(['lo','hi']):
    a=pair(g)
    for m in ['Q','K']:
        summary.append(dict(lo=lo,hi=hi,n=len(a),mode=m,**{v:a[v+'_'+m].mean() for v in ['all_conf','all_shift','same_conf','first_conf','late_conf','all_abs','medium_odds','high_odds','low_odds']}))
save(summary,'depth_summary')
z=dp[dp.hi==24576].query("lo==0").copy()
contrast(z,['low_odds','medium_odds','high_odds'],'odds','logodds')
# Compare the same set of tasks at each depth. End windows require both modes reaching the upper boundary.
depth_pairs=[]
for upper in [1024,4096,8192]:
    d=dp[(dp.hi==upper)&(dp.complete==1)]
    j=d.merge(dp[dp.hi==256],on=['uid','mode'],suffixes=('','_early'))
    for col in ['all_conf','same_conf','all_shift','all_abs','first_conf']:
        j['growth_'+col]=100*(j[col]-j[col+'_early'])
    a=pair(j)
    for m in ['Q','K']:
        depth_pairs.append(dict(upper=upper,n=len(a),mode=m,initial=a['all_conf_early_'+m].mean()*100,late=a['all_conf_'+m].mean()*100,early90=a['all_shift_early_'+m].mean()*100,late90=a['all_shift_'+m].mean()*100))
    contrast(j,[c for c in j.columns if c.startswith('growth_')],'length',str(upper))
save(depth_pairs,'depth_fixed')
a=pd.read_csv(R/'h148_offline/outcomes.csv')
a=a[a.primary].copy();assert len(a)==1632 and a.clean.all() and (a.delta==a.h17-a.native).all()
a['swap_rate']=100*a.swaps/a.checks.replace(0,np.nan)
a['proposal_rate']=100*a.proposals/a.checks.replace(0,np.nan)
a['loglen']=np.log1p(a.length)
p=pd.read_csv(next((Path.home()/'Downloads').glob('dream_h35*/per_id.csv')))
p['uid']=p.ds+'/'+p.id.astype(str);p['mode']=p['mode'].str[0].map({'d':'K','q':'Q'})
h=h.merge(p[['uid','mode','control','h17','gate_fixed','gate_spoiled','gate_n','swaps']],on=['uid','mode'],validate='1:1')
h=h.merge(pd.read_csv(R/'h148_offline/outcomes.csv'),on=['uid','mode'],suffixes=('_35',''),validate='1:1')
assert len(h)==226 and (h.h17_35==h.h17).all() and (h.native==h.control).all() and (h.swaps_35==h.swaps).all()
g=read('gate_margins')
g['gain']=g.fixed-g.spoiled
g['rank_only']=g['diff']*(1-g.tie)
g['max_drop']=100*g.max_drop
g['rank_cost']=100*g.loss
assert len(g)==31138 and g.gain.sum()==1546
g1=g.groupby('key').agg(gain_rate=('gain','mean'),rank_disagree=('rank_only','mean'),max_drop=('max_drop','mean'),rank_cost=('rank_cost','mean'),sw=('swap','sum'),net=('gain','sum'),gn=('gain','size')).reset_index()
h=h.merge(g1,left_on='key_35',right_on='key',suffixes=('','_gate'),validate='1:1')
assert (h.sw==h.swaps).all() and (h.net==h.gate_fixed-h.gate_spoiled).all() and (h.gn==h.gate_n).all()
h['gain_rate']*=100;h['rank_disagree']*=100
h['loglen']=np.log1p(h.length)
h['swap_rate']=100*h.sw/h.gn
contrast(h,['gain_rate','rank_disagree','max_drop','rank_cost','swap_rate'],'local','H35',False)
contrast(a,['swap_rate','proposal_rate'],'broad','all',False)
save(h,'H35_tasks')
# H115 is conditioned on a low-confidence native gate. Never use as full-trajectory confidence.
u=s[s.src=='H115'].copy();u['tag']=u.key.str[4:]
u=u.merge(a[['uid','mode','tag','native','h17','delta','bench','strict_pair','native_len','swap_rate','proposal_rate']],on=['uid','mode','tag'],validate='1:1')
u['loglen']=np.log1p(u.native_len)
u['rank_disagree']=100*u.gated_top_diff/u.steps
u['max_drop']=100*(u.max_b-u.max_q)/u.steps
save(u,'H115_tasks')
contrast(u,['shift','absolute','rank_disagree','max_drop'],'native','H115')
outcomes=[]
for name,df in [('all',a),('strict',a[a.strict_pair]),('H35',h[h.primary]),('H35_raw',h),('H115',u)]+[(k,v) for k,v in a.groupby('bench')]:
    p=pair(df)
    assert (p.bench_Q==p.bench_K).all()
    for m in ['Q','K','Q-K']:
        y=p.delta_Q-p.delta_K if m=='Q-K' else p['delta_'+m]
        test('outcome',name+'_'+m,100*y)
        outcomes.append(dict(scope=name,mode=m,n=len(p),positive=sum(y>0),negative=sum(y<0),net=y.sum(),pp=100*y.mean(),mcnemar=binomtest(sum(y>0),sum(y!=0)).pvalue if m!='Q-K' and sum(y!=0) else None))
save(outcomes,'outcomes')
def ols(name,p,x,y,extra,family):
    # HC3 across independent paired tasks. One SD of within-sample predictor.
    printcols=[x,y]+extra
    v=p.dropna(subset=printcols)
    if len(v)<15 or v[x].std()<1e-12:return
    ctr=pd.get_dummies(v.bench,drop_first=True,dtype=float)
    X=np.column_stack([np.ones(len(v)),(v[x]-v[x].mean())/v[x].std(),v[extra],ctr])
    if np.linalg.matrix_rank(X)<X.shape[1]:return
    Y=v[y].values
    L=np.linalg.pinv(X);b=L@Y;leverage=(L.T*X).sum(1)
    if leverage.max()>.99999:return
    se=np.linalg.norm(L[1]*(Y-X@b)/(1-leverage));df=len(Y)-X.shape[1];t=student.ppf(.975,df)
    models.append(dict(family=family,name=name,x=x,y=y,controls=','.join(extra),n=len(Y),mean_x=v[x].mean(),sd=v[x].std(),beta=b[1],lo=b[1]-t*se,hi=b[1]+t*se,p=2*student.sf(abs(b[1]/se),df) if se else 1))
for source,df,pred in [('H35',h,['shift','threshold','absolute','flip','rank_disagree','gain_rate','max_drop']),('H115',u,['shift','absolute','rank_disagree','max_drop'])]:
    if source=='H35':df=df[df.primary]
    p=pair(df);p['bench']=p.bench_Q
    p['Y']=100*(p.delta_Q-p.delta_K)
    p['Yswap']=p.swap_rate_Q-p.swap_rate_K
    p['dlen']=p.loglen_Q-p.loglen_K
    for x in pred:
        # Positive for larger confidence deficit in Q, or larger error/disagreement in Q.
        p[x]=(p[x+'_Q']-p[x+'_K'])*(-1 if x in ['shift','threshold'] else 1)
    save(p.reset_index(),'contrasts_'+source)
    for x in pred:
        for response in ['Y','Yswap']:
            for extra in [['native_Q','native_K'],['native_Q','native_K','dlen']]:
                ols(source,p,x,response,extra,'answers' if response=='Y' else 'routing')
        ols(source+'_same',p[p.native_Q==p.native_K],x,'Y',['native_Q'],'same_start')
    for mode in ['Q','K']:
        d=df[df['mode']==mode].copy();d['Y']=100*d.delta
        for x in pred:
            if x in ['shift','threshold']:d[x]=-d[x]
            ols(source+'_'+mode,d,x,'Y',['native','loglen'],'single')
# H168: isolate cached keys vs values one layer at a time. Pmax can refer to a different token.
z=zipfile.ZipFile(R/'h168_diagnostics/H168_diagnostics88.zip')
meta=pd.read_csv(R/'h168_diagnostics/states.csv')
patch=[]
for r in meta.drop_duplicates('state').itertuples():
    x=js.loads(z.read(r.id+'.json'))
    b=x['bf']['pmax'];q=x['quant']['pmax']
    for i,layer in enumerate(x['layer_tests']):
        for name,val in layer['patch'].items():
            f=val['pmax']
            patch.append(dict(id=r.id,mode=r.mode,uid=r.uid,role=r.role,layer=i+1,part=name,
                       same=int(val['top']==x['bf']['top']==x['quant']['top']),base=q,reference=b,patched=f,delta=f-q,
                       absolute=abs(f-q),closer=abs(q-b)-abs(f-b),cos=layer['delta']['residual']['cos']))
d=pd.DataFrame(patch);save(d,'patches')
save(d.groupby(['mode','part','layer'])[['absolute','delta','closer','cos']].mean().reset_index(),'patch_layers')
for mode,g in d.groupby('mode'):
    for scope,sub in [('all',g),('same',g[g.same==1])]:
        v=sub.groupby(['uid','part'])[['absolute','closer','delta']].mean().unstack()
        for metric in ['absolute','closer','delta']:
            k=v[metric]['prefix_keys'];val=v[metric]['prefix_values']
            for name,dif in [('K',k),('V',val),('K-V',k-val)]:
                if metric=='absolute' and name!='K-V':continue
                test('patch',mode+'_'+scope+'_'+metric+'_'+name,100*dif)
save(adj(tests),'tests');save(adj(models),'models');save(details,'paired_values')
print('verified H35',len(h),'native',len(u),len(pair(u)),'outcomes',len(pair(a)),'patches',len(d),'tests',len(tests),'models',len(models))

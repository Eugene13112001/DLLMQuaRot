"""Paired task comparisons and outcome associations. CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import t as student,binomtest
O=Path('out/h171_offline')
def read(f):return pd.read_csv(O/f,low_memory=False)
def save(t,name):pd.DataFrame(t).to_csv(O/(name+'.csv'),index=False,float_format='%.12g')
rng=np.random.default_rng(17101)
tests=[];details=[];models=[]
def holm(rows):
    a=pd.DataFrame(rows)
    for _,z in a.groupby('family'):
        p=z.p.dropna().sort_values()
        a.loc[p.index,'holm']=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return a
def test(family,scope,mode,metric,x):
    x=x.dropna()
    if len(x)<5:return
    assert x.index.is_unique
    z=x.values.astype(float);w=z[np.abs(z)>1e-11];obs=abs(w.sum())
    if obs<1e-10:p=1.
    elif len(w)<=17:
        a=np.zeros(1)
        for k in w:a=np.r_[a+k,a-k]
        p=np.mean(abs(a)>=obs-1e-10)
    else:
        cnt=0
        for _ in range(50):
            signs=rng.integers(2,size=(1000,len(w)),dtype=np.int8)*2-1
            cnt+=sum(abs(signs@w)>=obs-1e-10)
        p=(1+cnt)/50001
    ci=np.quantile(rng.choice(z,(10000,len(z))).mean(1),[.025,.975])
    k=dict(family=family,scope=scope,mode=mode,metric=metric)
    tests.append(dict(**k,n=len(z),positive=sum(w>0),negative=sum(w<0),mean=z.mean(),lo=ci[0],hi=ci[1],p=p))
    details.extend(dict(**k,uid=i,value=y) for i,y in x.items())
def contrasts(d,cols,family,scope,paired=True):
    for col in cols:
        p=d.pivot(index='uid',columns='mode',values=col)
        for m in 'QK':test(family,scope,m,col,p[m])
        if paired:test(family,scope,'Q-K',col,p.Q-p.K)
def aggregate(g):
    g=g.copy()
    for f in ['q_common','l_common','q_relative','l_relative','q_rms','l_rms']:
        g[f]=g[f]**2*g['size']
    for k in ['common','relative']:
        g['improve_'+k]=100*(g['gain_'+k]>1e-9)
    g['recover']=g.fixed.where(g.mismatch==1)
    g['harm']=g.spoiled.where(g.mismatch==0)
    g['pair_gain']=g.gain_pair.where(g.mismatch==1)
    g['over_raw']=g.net-g.raw_net
    g['q_bias']=g.q_signed*g['size'];g['l_bias']=g.l_signed*g['size']
    z=g.groupby(['uid','mode'])
    s=z[['q_common','l_common','q_relative','l_relative','q_rms','l_rms','size','q_bias','l_bias']].sum()
    for f in ['common','relative','rms']:
        for k in ['q','l']:
            a=k+'_'+f;s[a]=np.sqrt(s[a]/s['size'])
        s['gain_'+f]=s['q_'+f]-s['l_'+f]
    for k in ['q_bias','l_bias']:s[k]/=s['size']
    s['shift']=s.l_bias-s.q_bias
    s=s.join(z[['improve_common','improve_relative','pair_gain','gain','q_loss','h_loss']].mean())
    s=s.join(100*z[['recover','harm','net','raw_net','proposal','swap','over_raw','mismatch']].mean())
    s['events']=z.size()
    return s.reset_index()
g=read('gates.csv.gz')
aux=read('extra_matched.csv.gz')
a=read('all_outcomes.csv')
direct=aggregate(g)
main=['gain_common','gain_relative','gain_rms','shift','net','gain','over_raw','pair_gain']
contrasts(direct,main,'direct','full')
u=pd.concat([g,aux],ignore_index=True)
assert not u.duplicated(['mode','state']).any()
agg=[]
for scope,sel in [('full',g),('all_unique',u),('untied',g[g.untied==1]),('same3',g[g.same3==1]),('strict',g[g.strict==1]),('before',g[g.groupby('key')['swap'].cumsum()==g['swap']]),('early',g[g.block<1024]),('late',g[g.block>=4096]),('swapped',g[g['swap']==1])]:
    b=aggregate(sel);agg.append(b.assign(scope=scope))
    if scope!='full':contrasts(b,['gain_common','gain_relative','net'],'sensitivity',scope)
ag=pd.concat(agg,ignore_index=True)
save(ag,'task_metrics')
save(ag.groupby(['scope','mode']).mean(numeric_only=True).reset_index().merge(ag.groupby(['scope','mode']).size().reset_index(name='tasks')),'summary')
# Direction on a fixed state. Do not equate exact BF position with answer correctness.
g['common_better']=np.select([g.gain_common>1e-9,g.gain_common< -1e-9],['better','worse'],'equal')
g['relative_better']=np.select([g.gain_relative>1e-9,g.gain_relative< -1e-9],['better','worse'],'equal')
g['status']=np.select([g.fixed==1,g.spoiled==1,g.other==1,g.mismatch==1],['fixed','spoiled','other','miss'],'stay')
ref=pd.read_csv(O.parent/'h103_offline/checks.csv.gz',usecols=['key','n','swap_kind','status','hnet'])
g=g.merge(ref,on=['key','n'],suffixes=('','_ref'),validate='1:1')
assert len(g)==31138 and (g.status==g.status_ref).all() and (g.net==g.hnet).all()
def cuts(df,cols,name):
    t=df.groupby(cols).agg(rows=('key','size'),tasks=('uid','nunique'),swaps=('swap','sum'),fixed=('fixed','sum'),spoiled=('spoiled','sum'),net=('net','sum'),net_pp=('net',lambda x:100*x.mean()),common=('gain_common','mean'),relative=('gain_relative','mean'),bf_gain=('gain','mean'))
    save(t.reset_index(),name)
cuts(g,['mode','status'],'by_decision')
cuts(g,['mode','kind'],'by_disagreement')
cuts(g[g['swap']==1],['mode','swap_kind'],'by_swap_kind')
cuts(g,['mode','relative_better','common_better'],'joint')
cuts(g,['mode','relative_better'],'by_relative')
cuts(g,['mode','common_better'],'by_common')
for field in ['relative','common']:
    flag=field+'_better'
    for m,d in g.groupby('mode'):
        for scope,w,y in [('mismatch',d[d.mismatch==1],'fixed'),('match',d[d.mismatch==0],'spoiled'),('all',d,'swap'),('net',d,'net')]:
            t=w.groupby(['uid',flag])[y].mean().unstack()
            test('association',scope,m,field,100*(t.better-t.worse))
        for col in ['gain_'+field]:
            t=d[d.net!=0].groupby(['uid','status'])[col].mean().unstack()
            test('association','fixed_minus_spoiled',m,col,t.fixed-t.spoiled)
for kind,d in g[g['swap']==1].groupby('swap_kind'):
    sg=d.groupby(['uid','mode']).agg(net=('net','mean'),gain=('gain','mean'),relative=('gain_relative','mean'),common=('gain_common','mean')).reset_index()
    sg.net*=100
    contrasts(sg,['net','relative','common'],'kind',kind)
# Independent arithmetic by H35 source and final answer, excluding scoring conflicts.
a=a[['uid','key','mode','bench','result','native','h17','delta','primary','clean','strict_pair','length','checks','swaps','logchecks','loglen','proposal_share','swap_share','change_gap','later_flip','first_margin','first_gap','first_flip','first_distance','first_check_gap']]
d=direct.merge(a,on=['uid','mode'],validate='1:1')
assert len(d)==226 and (d.events==d.checks).all()
save(d,'direct_answers')
e=d[d.primary].copy()
def table(x,cols,name):
    t=x.groupby(['mode','result'])[cols].mean()
    t.insert(0,'tasks',x.groupby(['mode','result']).size())
    save(t.reset_index(),name)
table(e,['q_common','l_common','gain_common','q_relative','l_relative','gain_relative','net','gain','recover','harm','swap'],'direct_by_answer')
# Before the first accepted change, H115 can serve as a separate scalar and position reference only.
w=read('prefix.csv.gz')
w['delta_margin']=w.lgap-w.qgap
w['error_q']=abs(w.qgap-w.bgap);w['error_l']=abs(w.lgap-w.bgap)
w['first_fix']=100*(w.net==1);w['first_loss']=100*(w.net==-1)
w.net*=100
pref=[]
for scope,s in [('all',w),('first_check',w[w['first']==1]),('first_swap',w[w['swap']==1]),('first_swap_untied',w[(w['swap']==1)&(w.untied==1)])]:
    t=s.groupby(['uid','mode'])[['net','margin_gain','gain','error_q','error_l','first_fix','first_loss','common','relative','lgap','qgap','bgap']].mean().reset_index()
    contrasts(t,['net','margin_gain','gain'],'prefix',scope,paired=False)
    pref.append(t.assign(scope=scope))
save(pd.concat(pref),'prefix_tasks')
t=w[w['swap']==1].merge(a[['key','native','delta','logchecks','first_flip','strict_pair']],on='key',validate='1:1')
save(t,'first_swaps')
table(t[t.primary],['net','first_fix','first_loss','margin_gain','gain','common','relative','first_flip'],'prefix_by_answer')
table(a[a.primary],['proposal_share','swap_share','change_gap','first_margin','first_flip','later_flip'],'broad_by_answer')
# Linear probability estimates with HC3. Compare fixes only among initial errors, losses only among correct controls.
def fit(x,mode,metric,scope,out,family,extra):
    y=x.dropna(subset=[metric,'delta']+extra).copy()
    if out=='fix':y=y[y.native==0]
    elif out=='loss':y=y[y.native==1]
    elif out=='direction':y=y[y.delta!=0]
    if len(y)<15 or y[metric].std()<1e-10 or y.delta.nunique()<2:return
    assert y.uid.is_unique
    controls=(['native'] if out=='net' else [])+extra
    z=y[metric]
    X=np.column_stack([np.ones(len(y)),(z-z.mean())/z.std(),y[controls].to_numpy(float),pd.get_dummies(y.bench,drop_first=True,dtype=float)])
    Y=100*(y.delta.values if out=='net' else (y.delta.values==(-1 if out=='loss' else 1)).astype(float))
    if np.linalg.matrix_rank(X)<X.shape[1]:return
    l=np.linalg.pinv(X);b=l@Y;h=(l.T*X).sum(1)
    if max(h)>.99999:return
    se=np.linalg.norm(l[1]*(Y-X@b)/(1-h))
    if se<1e-12:return
    df=len(Y)-len(b);r=student.ppf(.975,df)*se
    models.append(dict(family=family,scope=scope,mode=mode,metric=metric,out=out,n=len(y),positive=sum(y.delta>0),negative=sum(y.delta<0),controls='bench '+' '.join(controls),sd=z.std(),coef=b[1],lo=b[1]-r,hi=b[1]+r,p=2*student.sf(abs(b[1]/se),df)))
for family,b,cols in [('direct_answer',d,['gain_common','gain_relative','net','gain']),('prefix_answer',t,['net','margin_gain','gain','common','relative']),('broad_answer',a,['first_margin','first_gap','first_check_gap','swap_share','change_gap','first_flip','later_flip'])]:
    for m,s in b.groupby('mode'):
        for col in cols:
            for outcome in ['net','fix','loss','direction']:
                fit(s[s.primary],m,col,'primary',outcome,family,[])
            for scope,v,extra in [('clean',s[s.clean],[]),('strict',s[s.strict_pair],[]),('adjusted',s[s.primary],['logchecks'])]:
                fit(v,m,col,scope,'net',family+'_sensitivity',extra)
# Within-task comparison of effects in the two quantizers, accounting for both baseline scores.
for scope,b,cols in [('direct',e,['gain_common','gain_relative','net','gain']),('prefix',t[t.primary],['net','margin_gain','gain']),('broad',a[a.primary],['change_gap','swap_share','first_margin','first_flip'])]:
    j=b[b['mode']=='Q'].merge(b[b['mode']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
    j['native']=j.native_Q;j['delta']=j.delta_Q-j.delta_K
    for col in cols:
        j[col]=j[col+'_Q']-j[col+'_K']
        fit(j,'Q-K',col,scope,'net','paired_difference',['native_K'])
early=[]
for scope,sel in [('check',g),('swap',g[g['swap']==1])]:
    b=sel.sort_values('n').drop_duplicates('key').merge(a[['key','primary','delta','native','bench','result']],on='key',validate='1:1')
    early.append(b.assign(scope=scope))
    for m,s in b[b.primary].groupby('mode'):
        for col in ['gain_relative','gain_common','gain']:
            for out in ['net','fix','loss']:
                fit(s,m,col,scope,out,'early_answer',[])
save(pd.concat(early),'early_answers')
save(holm(tests),'tests');save(holm(models),'models')
pd.DataFrame(details).to_csv(O/'task_contrasts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
print('tests',len(tests),'models',len(models),'primary',len(e),'prefix',len(t),'wide',len(a))

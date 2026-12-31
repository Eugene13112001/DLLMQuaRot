"""Independent checks for the event table, task splits, model predictions and tests."""
from risk import fold,predict,O,pd,np,read
import sys,json,hashlib,scipy
from scipy.stats import mannwhitneyu

def csv(k):
    return pd.read_csv(O/(k+'.csv'))
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-10)
totals=csv('counts').set_index(['scope','mode'])
coverage=[]
for r in csv('duplicates').itertuples():
    a=read(r.src)
    c=csv(r.src+'_coverage')
    coverage.append(c)
    assert c.competitive.sum()==r.initial==len(a)
    assert not r.conflicting and a.drop_duplicates(['mode','state']).shape[0]==r.unique
    same(a.token,(a.qt!=a.bt).astype(int))
    same(a.order,(a.qpos!=a.bfpos).astype(int))
    if r.src!='H35':continue
    for scope,t in [('H35_forced',a),('H35_gate',a[a.gate==1])]:
        for m,d in t.groupby('mode'):
            row=totals.loc[scope,m]
            same(np.bincount(d.token+2*d.order),row[['neither','token_only','order_only','both']].values)
            same(d.token.corr(d.order),row.phi)
    old=pd.read_csv(O.parent/'h171_offline/gates.csv.gz')
    t=a[a.gate==1].merge(old[old.src=='H35'],on=['key','n','mode','uid'],validate='1:1')
    assert len(t)==31138
    same(t['order'],t.mismatch)
    same(t.token,(t.qtoken!=t.btoken).astype(int))
    same(t.order-t.h17,t.net)
    same(t.qpos,t.a)
    same(t.bfpos,t.bf)
    b=csv('balanced_counts')
    assert len(b)==180 and b.uid.nunique()==45
    for m in 'QK':
        d=a[(a['mode']==m)&a.uid.isin(b.uid)]
        v=[s.token.corr(s.order) for s in (d[d.block<1024],d[d.block>=4096])]
        print('depth',m,v)
        w=csv('conditional').query("family=='length'").set_index('mode')
        same(v[1]-v[0],w.loc[m,'value'])
c=pd.concat(coverage)
assert len(c)==2329 and c.paired.sum()==1028936 and c.slots.sum()==17101451 and c.bf_top2.sum()==0
z=read('predictions')
assert len(z)==112410 and (z.uid.map(fold)==z.fold).all()
assert z.groupby(['src','key','n']).train.nunique().eq(2).all()
for f in csv('parameters').to_dict('records'):
    t=z[(z.train==f['train'])&(z.group==f['group'])]
    tr=t[(t['mode']==f['train'])&(t.fold!=f['fold'])]
    assert len(tr)==f['n'] and tr.uid.nunique()==f['tasks']
    if f['fold']==-1:continue
    d=t[t.fold==f['fold']]
    assert not set(tr.uid)&set(d.uid)
    pred=predict(f,d)
    same(pred.values,d[pred.columns].values)
for r in csv('metrics').query("scope=='all'").itertuples():
    t=z[(z.train==r.train)&(z['mode']==r.mode)&(z.group==r.group)]
    y=t[r.target];s=t[r.model+'_'+r.target]
    same(((s-y)**2).mean(),r.brier)
    same(mannwhitneyu(s[y==1],s[y==0],method='asymptotic').statistic/(y.sum()*(len(y)-y.sum())),r.auc)
t=z.merge(read('joint_predictions'),validate='1:1').merge(csv('odds_model').drop(columns='n'),validate='m:1')
assert len(t)==len(z)
a,b,j=t.logistic_token,t.logistic_order,t.joint_both
assert (j>=0).all() and (j<=np.minimum(a,b)+1e-10).all() and (t.joint_union<=1+1e-10).all()
same(a+b-j,t.joint_union)
same(j*(1-a-b+j),t.theta*(a-j)*(b-j))
for name in ['statistics','conditional','odds','risk_tests','dependence_model']:
    for _,d in csv(name).dropna(subset=['p']).groupby('family'):
        d=d.sort_values('p')
        same(np.minimum(1,np.maximum.accumulate(d.p.values*np.arange(len(d),0,-1))),d.holm.values)
v=dict(status='OK',python=sys.version,scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
       coverage=len(c),paired=int(c.paired.sum()),slots=int(c.slots.sum()),h171=31138,predictions=len(z),
       inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(O.glob('H*.csv.gz'))})
(O/'validation.json').write_text(json.dumps(v,indent=2),encoding='utf8')
print(v)

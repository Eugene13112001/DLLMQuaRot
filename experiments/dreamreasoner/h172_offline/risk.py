"""Mirror of two-gap Gaussian DECAL and a calibration check, using K4/V4 at inference."""
from association import *
from scipy.optimize import minimize_scalar,minimize
from scipy.special import expit
from scipy.stats import rankdata
import hashlib
def fold(uid):
    return int(hashlib.sha256(('172:'+uid).encode()).hexdigest()[:10],16)%5
def auc(y,s):
    t=y.sum();n=len(y)-t
    if n<1 or t<1:return np.nan
    return (rankdata(s)[y==1].sum()-t*(t+1)/2)/(n*t)
def scale(x,y):
    def loss(a):
        p=np.clip(ndtr(-x/np.exp(a)),1e-14,1-1e-14)
        return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
    return np.exp(minimize_scalar(loss,bounds=(-9,3),method='bounded').x)
def design(t):
    return np.column_stack([np.ones(len(t)),np.log1p(t.m),np.log1p(20*t.g)])
def logistic(x,y):
    def f(b):
        z=x@b
        return np.logaddexp(0,z).sum()-z@y+.5*(b[1:]@b[1:]),x.T@(expit(z)-y)+np.r_[0,b[1:]]
    fit=minimize(f,np.zeros(3),method='L-BFGS-B',jac=True,options={'ftol':1e-12})
    assert fit.success
    return fit.x
def fit(t):
    m=t.m.to_numpy();g=t.g.to_numpy()
    x=design(t);a=t.token.to_numpy();b=t.order.to_numpy()
    return dict(n=len(t),tasks=t.uid.nunique(),shared=np.median(m),st=scale(m,a),so=scale(g,b),
        pt=a.mean(),po=b.mean(),pu=np.maximum(a,b).mean(),pb=(a*b).mean(),
        **{k+str(j):v for k,y in [('t',a),('o',b)] for j,v in enumerate(logistic(x,y))})
def predict(f,t):
    m=t.m.to_numpy();g=t.g.to_numpy();x=design(t)
    ret={}
    for name in ['base','shared','separate','logistic']:
        if name=='base':
            for key,kk in [('token','pt'),('order','po'),('union','pu'),('both','pb')]:
                ret[name+'_'+key]=np.repeat(f[kk],len(t))
            continue
        if name=='logistic':
            a,b=[expit(x@np.array([f[k+str(i)] for i in range(3)])) for k in ['t','o']]
        else:
            a=ndtr(-m/f['shared' if name=='shared' else 'st'])
            b=ndtr(-g/f['shared' if name=='shared' else 'so'])
        ret[name+'_token']=a;ret[name+'_order']=b
        ret[name+'_union']=a+b-a*b;ret[name+'_both']=a*b
    return pd.DataFrame(ret,index=t.index)
def main():
    a=pd.concat([read('H64'),read('H84')],ignore_index=True)
    assert a.m.notna().all() and (a.loc[a.top_ok==0,'m']<1e-6).all()
    a['fold']=a.uid.map(fold)
    a['both']=a.token*a.order;a['union']=a.token+a.order-a.both
    a['strict_margin']=(a.m>1e-6)&(a.g>0)&(a.bg>0)
    pars=[];preds=[];metrics=[];tests=[];cal=[];task=[]
    for group in ['gate','extra']:
        data=a[a.gate==int(group=='gate')]
        for train in 'QK':
            d=data[data['mode']==train]
            pars.append(dict(group=group,train=train,fold=-1,**fit(d)))
            for i in range(5):
                w=d[d.fold!=i];t=data[data.fold==i]
                assert not set(w.uid)&set(t.uid)
                f=fit(w);pars.append(dict(group=group,train=train,fold=i,**f))
                preds.append(t[['src','uid','mode','key','n','state','fold','gate','token','order','both','union','m','g','strict_margin']].assign(train=train,group=group).join(predict(f,t)))
    save(pars,'parameters')
    z=pd.concat(preds,ignore_index=True)
    assert len(z)==2*len(a) and not z.duplicated(['train','src','key','n']).any()
    z.to_csv(O/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    for (group,train,mode),t in z.groupby(['group','train','mode']):
        for scope,s in [('all',t),('untied',t[t.strict_margin]),('H64',t[t.src=='H64']),('H84',t[t.src=='H84'])]:
            for target in ['token','order','union','both']:
                y=s[target].values
                for name in ['base','shared','separate','logistic']:
                    p=s[name+'_'+target].values
                    k=dict(group=group,train=train,mode=mode,scope=scope,target=target,model=name)
                    e=(p-y)**2
                    metrics.append(dict(**k,n=len(s),tasks=s.uid.nunique(),obs=y.mean(),pred=p.mean(),auc=auc(y,p),brier=e.mean()))
                    if scope!='all' or name=='base':continue
                    f=pd.DataFrame(dict(uid=s.uid.values,y=y,p=p,score=(s['base_'+target].values-y)**2-e))
                    g=f.groupby('uid')
                    ts=g.score.mean()
                    u=g.apply(lambda b:auc(b.y.values,b.p.values),include_groups=False)
                    task.extend(dict(**k,uid=uid,brier_gain=r,auc=u.loc[uid]) for uid,r in ts.items())
                    for metric,x in [('brier_gain',ts.values),('auc_minus_half',u.dropna().values-.5)]:
                        if len(x)<8:continue
                        boot=rng.choice(x,(10000,len(x))).mean(1)
                        pval=2*ndtr(-abs(x.mean()/boot.std(ddof=1))) if boot.std()>0 else 1.
                        lo,hi=np.quantile(boot,[.025,.975])
                        tests.append(dict(**k,family=group+'_'+metric,metric=metric,n=len(x),value=x.mean(),lo=lo,hi=hi,p=pval))
                    for band,fr in f.groupby(pd.cut(f.p,np.linspace(0,1,11),include_lowest=True),observed=True):
                        cal.append(dict(**k,bin=str(band),n=len(fr),obs=fr.y.mean(),pred=fr.p.mean()))
    save(metrics,'metrics');save(holm(tests),'risk_tests');save(task,'task_scores');save(cal,'calibration')
    print(pd.DataFrame(pars).query("fold==-1").round(5).to_string(index=False))
    print(pd.DataFrame(metrics).query("scope=='all' and group=='gate' and train==mode and target!='both'").round(5).to_string(index=False))
if __name__=='__main__':main()

"""One odds ratio fitted in training per fold with unchanged two logistic marginals."""
from association import *
from risk import design,expit,fold,auc
from scipy.optimize import minimize_scalar
def joint(a,b,theta):
    # Positive smaller feasible root, rationalized for theta near 1.
    d=theta-1;c=1+d*(a+b)
    return 2*theta*a*b/(c+np.sqrt(np.maximum(0,c*c-4*theta*d*a*b)))
def solve(a,b,x,y):
    def loss(z):
        j=joint(a,b,np.exp(z))
        p=np.where(x,np.where(y,j,a-j),np.where(y,b-j,1-a-b+j))
        return -np.mean(np.log(np.maximum(1e-14,p)))
    return np.exp(minimize_scalar(loss,bounds=(-3,4),method='bounded').x)
if __name__=='__main__':
    p=read('predictions')
    scale=pd.read_csv(O/'parameters.csv')
    coefs=[];parts=[];tests=[]
    for f in scale.itertuples():
        t=p[(p.train==f.train)&(p['group']==f.group)]
        tr=t[(t['mode']==f.train)&(t.fold!=f.fold)]
        x=design(tr);a,b=[expit(x@np.array([getattr(f,k+str(i)) for i in range(3)])) for k in ['t','o']]
        theta=solve(a,b,tr.token.values,tr.order.values)
        coefs.append(dict(group=f.group,train=f.train,fold=f.fold,n=len(tr),theta=theta))
        if f.fold<0:continue
        z=t[t.fold==f.fold].copy()
        assert not set(tr.uid)&set(z.uid)
        z['joint_both']=joint(z.logistic_token,z.logistic_order,theta)
        z['joint_union']=z.logistic_token+z.logistic_order-z.joint_both
        parts.append(z)
    save(coefs,'odds_model')
    t=pd.concat(parts)
    assert len(t)==len(p) and (t.joint_both<=t[['logistic_token','logistic_order']].min(axis=1)+1e-10).all()
    assert (t.joint_union<=1+1e-10).all()
    t[['uid','key','n','group','fold','mode','train','joint_both','joint_union']].to_csv(O/'joint_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.12g')
    for (group,train,mode),d in t.groupby(['group','train','mode']):
        for target in ['both','union']:
            a=d['logistic_'+target];b=d['joint_'+target];y=d[target]
            x=((a-y)**2-(b-y)**2).groupby(d.uid).mean().values
            boot=rng.choice(x,(10000,len(x))).mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            tests.append(dict(family='all',group=group,train=train,mode=mode,target=target,obs=y.mean(),
              no_dep=a.mean(),joint=b.mean(),auc_ind=auc(y.values,a.values),auc_joint=auc(y.values,b.values),
              brier_ind=((a-y)**2).mean(),brier_joint=((b-y)**2).mean(),macro_gain=x.mean(),lo=lo,hi=hi,p=2*ndtr(-abs(x.mean()/boot.std(ddof=1)))))
    save(holm(tests),'dependence_model')
    print(holm(tests).query("group=='gate' and train==mode").round(6).to_string(index=False))

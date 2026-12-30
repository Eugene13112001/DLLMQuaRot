"""Conditional paired task bootstrap of mean seed AUC. Does not resample training."""
import numpy as np,pandas as pd
from learn import D,save
from functools import lru_cache
from scipy.stats import rankdata
from learn import masks
from evaluate import auc
t=pd.read_csv(D/'dataset.csv.gz')
picks=masks(t)
B=10000
log=[]
@lru_cache(None)
def load(plan):
    k=np.load(D/(plan+'.npz'))
    return k['scores'],list(k['levels']),list(k['models'])
def get(key):
    plan,level,model=key.split('/')
    sc,lv,m=load(plan)
    return sc[:,lv.index(level),int(plan!='pooled'),:,m.index(model)]
def group(test,kind,q,endpoint='bound'):
    y=t[endpoint].values
    use=picks[test]&((t.kind.values==kind)|(kind=='All'))&((t['mode'].values==q)|(q=='both'))&np.isfinite(y)&(y!=0)
    pos=np.where(use&(y>0))[0];neg=np.where(use&(y<0))[0]
    if not len(pos)*len(neg):return
    uid,g=np.unique(t.uid.values,return_inverse=True)
    u,k=np.unique(g[np.r_[pos,neg]],return_inverse=True)
    a=k[:len(pos)];b=k[len(pos):]
    n=len(u)
    W=np.random.default_rng(130031).multinomial(n,np.full(n,1/n),B).astype(float)
    den=(W@np.bincount(a,minlength=n))*(W@np.bincount(b,minlength=n))
    W=W[den>0];den=den[den>0]
    @lru_cache(None)
    def val(key):
        if key=='chance':return .5,np.full(len(den),.5)
        z=get(key)
        diff=z[:,pos,None]-z[:,None,neg]
        mat=np.zeros((n,n))
        np.add.at(mat,(a[:,None],b[None,:]),((diff>0)+.5*(diff==0)).mean(0))
        v=mat.sum()/(len(a)*len(b))
        assert abs(v-auc(y[use],z[:,use]).mean())<1.e-10
        return v,((W@mat)*W).sum(1)/den
    def add(l,r,family='explore'):
        e,d=val(l);base,bds=val(r);dif=d-bds
        m=e-base
        low,high=np.quantile(dif,[.025,.975])
        p=(1+np.sum(abs(dif-m)>=abs(m)-1e-14))/(len(dif)+1)
        log.append(dict(test=test,kind=kind,target=q,endpoint=endpoint,left=l,right=r,family=family,
           n=use.sum(),tasks=n,npos=len(a),nneg=len(b),boot=len(den),auc=e,base=base,diff=m,lo=low,hi=high,p_centered=p))
    if endpoint=='delta':
        add(test+'/full/G','chance')
        return
    if test=='strict':
        for l,r in [('top2/full/G','top2/matched/G'),('top2/matched/G','strict/full/G'),('top2/full/G','strict/full/G')]:
            add(l,r)
        return
    key=test+'/'
    family='main18' if q=='both' else 'explore'
    for l,r in [('128/G','16/G'),('full/G','128/G'),('full/G','full/A')]:
        add(key+l,key+r,family)
    for l in ['full/G','full/C','full/A']:
        add(key+l,'chance')
    add(key+'full/G',key+'16/G')
    if test=='top2':
        add('same32/96/G','same32/32/G')
        add('top2/full/G','all/full/G')
    if test=='all' and kind!='All':
        add(kind.lower()+'/full/G','all/full/G')
    val.cache_clear()
for test in ['all','top2','strict']:
    for kind in ['All','Pure','Mixed']:
        for q in (['both'] if test=='strict' else ['both','Q','K']):
            group(test,kind,q)
            if test!='strict':group(test,kind,q,'delta')
out=pd.DataFrame(log)
ix=out.query("family=='main18'").sort_values('p_centered').index
assert len(ix)==18
out.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(out.loc[ix,'p_centered'].values*np.arange(18,0,-1)))
save(out,'bootstrap.csv')
print(out.loc[ix,['test','kind','left','right','diff','lo','hi','p_centered','holm']].round(4).to_string(index=False))

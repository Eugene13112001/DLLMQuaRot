"""Independent replay comparisons, kernel model, transfer of revision scores to real A/B forks."""
from fit import *
from scipy.linalg import solve
from scipy.stats import rankdata
def auc(y,s):
    y=np.asarray(y,bool);n=y.sum()
    return (rankdata(s)[y].sum()-n*(n+1)/2)/n/(len(y)-n) if 0<n<len(y) else np.nan
def main():
    source=next(p for p in O.parents if (p/'out/h125_offline').exists())/'out/h125_offline'
    v=pd.read_csv(source/'predictions.csv.gz')
    t=pd.read_csv(source/'temporal.csv.gz',usecols=['key','n','pos','point','uid','mode'])
    z=v.query("group=='leader' and target=='revised'").merge(t,on=['point','uid','mode'],validate='m:1')
    z=z.rename(columns={'static':'h125static','dynamic':'h125dynamic'})
    z[['key','n','pos','route','h125static','h125dynamic']].to_csv(O/'previous.csv.gz',index=False)
    g=tab('answer')
    h=pd.read_csv(source/'answer_predictions.csv').query("route=='cross'")
    assert set(h.fid)<=set(g.fid)
    y=pd.read_csv(source/'outcomes.csv.gz')
    y=y[y.delta.notna()&y.fid.isin(g.fid)]
    assert y.groupby('fid').hkey.nunique().max()==1
    consistent=y.groupby('fid').delta.nunique()
    pd.DataFrame(dict(fid=g.fid,match125=g.fid.isin(h.fid),consistent=g.fid.map(consistent).eq(1))).to_csv(O/'links.csv.gz',index=False)
    info,w=column_info(g,'answer')
    x=vec('answer',g['sample'].to_numpy()).reshape(len(g),-1)*.5
    b=vec('alternative',g['sample'].to_numpy()).reshape(len(g),-1)*.5
    # Gaussian kernel over the concatenated normalized hidden vectors. No dimensionality reduction.
    sim=(x@x.T+b@b.T)*.5
    kernel=np.exp(2*(sim.astype(float)-1))
    coef=np.zeros(w.shape);bias=np.zeros(w.shape[1])
    for j in range(w.shape[1]):
        ix=w[:,j]>0
        K=kernel[ix][:,ix]+np.diag(1/w[ix,j])
        Y=g.y.to_numpy()[ix]
        ab=solve(K,np.column_stack([Y,np.ones(len(Y))]),assume_a='pos')
        bias[j]=ab[:,0].sum()/ab[:,1].sum()
        coef[ix,j]=ab[:,0]-bias[j]*ab[:,1]
    pred=kernel@coef+bias
    meta=pd.DataFrame(info)
    np.savez_compressed(M/'answer_kernel.npz',weight=coef,intercept=bias,train=meta.train.to_numpy(str),held=meta.held.to_numpy(),scale=2.,samples=g['sample'].to_numpy())
    with np.load(M/'leader_full.npz',allow_pickle=False) as m:
        revision=np.column_stack([scalars(g),x])@m['weight']+m['intercept']
        assert np.array_equal(m['train'],meta.train) and np.array_equal(m['held'],meta.held)
    result=[]
    for src in ['Q','K','joint']:
        ix=meta.index[meta.train.eq(src)].min()+g.fold.to_numpy()
        r=g[['sample','uid','mode','kind','aligned','y','delayedA','fid','goldA','goldB']].copy()
        r['route']='joint' if src=='joint' else np.where(r['mode']==src,'within','cross')
        r['kernel']=pred[np.arange(len(g)),ix];r['risk']=revision[np.arange(len(g)),ix]
        result.append(r)
    r=pd.concat(result)
    r[['sample','route','kernel','risk']].to_csv(O/'extra.csv',index=False)
    v=pd.read_csv(O/'answer_oof.csv.gz')
    r=r.merge(v,on=['uid','mode','kind','route','sample','y'],validate='1:1')
    r.to_csv(O/'answer_detail.csv',index=False)
    tables=[]
    for (route,k),z in pd.concat([r[r.aligned],r[r.aligned].assign(kind='all')]).groupby(['route','kind']):
        hit=z.y.ne(0)
        tables.append(dict(route=route,kind=k,n=len(z),tasks=z.uid.nunique(),revised=z.delayedA.sum(),auc_change=auc(z.delayedA,z.risk),auc_sign=auc(z.y[hit]==1,z.risk[hit]),
            changed_gain=((z.delayedA==1)&(z.y==1)).sum(),changed_harm=((z.delayedA==1)&(z.y==-1)).sum(),
            stable_gain=((z.delayedA==0)&(z.y==1)).sum(),stable_harm=((z.delayedA==0)&(z.y==-1)).sum()))
    pd.DataFrame(tables).to_csv(O/'risk.csv',index=False)
    print(pd.DataFrame(tables).query("route=='cross'").round(4).to_string(index=False))
if __name__=='__main__':main()

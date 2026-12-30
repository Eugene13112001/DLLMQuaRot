"""Secondary check of F against equally large random subsets, matched by layer and source."""
from fit import *
from stats import auc
def run():
    t,v=load()
    x=features(t,v,'Q')['A'];y=t.bound.to_numpy(float)
    reps=500
    indexes=np.zeros((2,reps+1,128),dtype=np.int32)
    beta=np.zeros((2,reps+1,5,128));pred=np.zeros((len(t),reps+1))
    rng=np.random.default_rng(132502)
    for i,src in enumerate(['Q','K']):
        idx=indexes[i]
        idx[0]=(np.arange(4)[:,None]*4096+np.load(D/f'axes_{src}.npz')['top']).ravel()
        for j in range(1,len(idx)):
            idx[j]=np.concatenate([l*4096+rng.choice(4096,32,replace=False) for l in range(4)])
        for f in range(5):
            tr=np.where((t['mode']==src)&(t.fold!=f))[0]
            te=np.where((t['mode']!=src)&(t.fold==f))[0]
            assert not set(t.uid.iloc[tr])&set(t.uid.iloc[te])
            for j,cols in enumerate(idx):
                a=x[np.ix_(tr,cols)]
                m=a.T@a
                m.flat[::129]+=np.trace(m)/len(tr)
                w=solve(m,a.T@y[tr],assume_a='pos')
                beta[i,j,f]=w
                pred[te,j]=x[np.ix_(te,cols)]@w
    ref=pd.read_csv(D/'scores.csv.gz').query("plan=='all' and route=='cross'").sort_values('row')
    assert abs(ref.F.values-pred[:,0]).max()<1.e-10
    np.savez_compressed(D/'random_models.npz',sources=['Q','K'],fold=t.fold.values,beta=beta,cols=indexes,scores=pred)
    with np.load(D/'random_models.npz') as u:
        c=u['cols'];b=u['beta'];p=u['scores']
        for i,src in enumerate(u['sources']):
            for f in range(5):
                te=np.where((t['mode']!=src)&(t.fold==f))[0]
                for j,cols in enumerate(c[i]):
                    assert np.allclose(x[np.ix_(te,cols)]@b[i,j,f],p[te,j],atol=1e-10,rtol=0)
    out=[];rows=[]
    for target in ['both','Q','K']:
        for kind in ['All','Pure','Mixed']:
            sel=(y!=0)&((kind=='All')|(t.kind==kind))&((target=='both')|(t['mode']==target))
            a=auc(y[sel],pred[sel])
            rows.extend(dict(target=target,kind=kind,draw=j,auc=r) for j,r in enumerate(a))
            out.append(dict(target=target,kind=kind,F=a[0],median=np.median(a[1:]),p025=np.quantile(a[1:],.025),p975=np.quantile(a[1:],.975),random_ge_F=int((a[1:]>=a[0]).sum()),draws=reps))
    save(rows,'random_auc.csv');save(out,'random_summary.csv')
    print(pd.DataFrame(out).round(4).to_string(index=False))
if __name__=='__main__':run()

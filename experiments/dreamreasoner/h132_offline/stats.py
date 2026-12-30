"""Paired bootstrap conditional on out-of-fold predictions. Repeated folds are a sensitivity check."""
from fit import D,save,models
from scipy.stats import rankdata
import numpy as np,pandas as pd
def auc(y,x):
    pos=(y==1);n=pos.sum();m=len(y)-n
    if not n*m:return np.full(x.shape[1],np.nan)
    return (rankdata(x,axis=0)[pos].sum(0)-n*(n+1)/2)/(n*m)
def adjust(df,rows,p,to):
    ix=df.loc[rows].dropna(subset=[p]).sort_values(p).index
    df.loc[ix,to]=np.minimum(1,np.maximum.accumulate(df.loc[ix,p].values*np.arange(len(ix),0,-1)))
def boot(z,rep):
    pos=z.bound.values==1;neg=~pos
    u,ij=np.unique(z.uid,return_inverse=True)
    a,b=ij[pos],ij[neg]
    w=np.random.default_rng(132500).multinomial(len(u),np.full(len(u),1/len(u)),rep).astype('f')
    den=(w@np.bincount(a,minlength=len(u)))*(w@np.bincount(b,minlength=len(u)))
    w=w[den>0];den=den[den>0]
    dist=[];macro=[];same=[]
    for k in models:
        x=z[k].values
        d=x[pos,None]-x[None,neg];ok=(d>0)+.5*(d==0)
        mat=np.zeros((len(u),len(u)),dtype='f')
        np.add.at(mat,(a[:,None],b[None,:]),ok)
        dist.append(((w@mat)*w).sum(axis=1)/den)
        wt=1/np.bincount(ij)
        macro.append(wt@mat@wt/((wt[a].sum())*(wt[b].sum())))
        ids=z.id.to_numpy(dtype=object)
        eq=ids[pos,None]==ids[None,neg]
        same.append(ok[eq].mean() if eq.any() else np.nan)
    return np.stack(dist,axis=1),macro,same
def pvalue(v,x):
    return (1+(np.abs(v-x)>=abs(x)-1.e-14).sum())/(1+len(v))
def run():
    data=pd.read_csv(D/'scores.csv.gz')
    out=[];stats=[];domain=[]
    for (plan,seed,route),t in data.groupby(['plan','seed','route'],sort=False):
        for target in ['both','Q','K']:
            u=t[(t['mode']==target)|(target=='both')]
            for kind in ['All','Pure','Mixed']:
                if plan.startswith('only') and plan!='only'+kind:continue
                g=u[(u.kind==kind)|(kind=='All')]
                z=g[g.bound!=0]
                if z.bound.nunique()<2:continue
                y=z.bound.values;x=z[models].values
                v=auc(y,x);full=auc(g.bound.values,g[models].values)
                acc=((x>0)==(y[:,None]>0)).mean(axis=0)
                bac=0.5*((x[y>0]>0).mean(axis=0)+(x[y<0]<=0).mean(axis=0))
                corr=(x>0).sum(axis=0)
                meta=dict(plan=plan,seed=seed,route=route,target=target,kind=kind,n=len(g),known=len(z),tasks=z.uid.nunique(),pos=(y>0).sum(),neg=(y<0).sum())
                for j,k in enumerate(models):
                    out.append(dict(**meta,model=k,auc=v[j],delta=v[j]-v[0],auc_vs_rest=full[j],accuracy=acc[j],balanced=bac[j],predict_B=corr[j]))
                if plan=='repeat':continue
                if route=='cross' and plan in ('all','unseen') and target=='both':
                    for ds,h in z.groupby(z.uid.str.split('/').str[0]):
                        av=auc(h.bound.values,h[models].values)
                        for j,k in enumerate(models):domain.append(dict(plan=plan,kind=kind,bench=ds,known=len(h),tasks=h.uid.nunique(),model=k,auc=av[j]))
                if not (plan=='all' or (target=='both' and route=='cross')):continue
                if route!='cross' and target!='both':continue
                rep=10000 if route=='cross' and target=='both' else 5000
                dist,macro,same=boot(z,rep)
                for j,k in enumerate(models):
                    a=dist[:,j];b=a-dist[:,0];lo,hi=np.quantile(a,[.025,.975]);dl,dh=np.quantile(b,[.025,.975])
                    stats.append(dict(**meta,model=k,auc=v[j],lo=lo,hi=hi,delta=v[j]-v[0],dlo=dl,dhi=dh,vs_chance=pvalue(a-.5,v[j]-.5),
                      vs_A=pvalue(b,v[j]-v[0]) if j else np.nan,boot=len(a),equal_task=macro[j],same_model=same[j]))
        if plan!='repeat':print(plan,route,flush=True)
    st=pd.DataFrame(stats);allm=pd.DataFrame(out)
    for plan in ['all','h130','unseen']:
        sel=(st.plan==plan)&(st.route=='cross')&(st.target=='both')&st.model.isin(list('ABCDEFG'))
        assert sel.sum()==21
        adjust(st,sel,'vs_chance','holm21');adjust(st,sel,'vs_A','holm18')
    for route in ['within','pooled']:
        sel=(st.plan=='all')&(st.route==route)&(st.target=='both')&st.model.isin(list('ABCDEFG'))
        adjust(st,sel,'vs_chance','holm21');adjust(st,sel,'vs_A','holm18')
    save(st,'statistics.csv');save(allm,'metrics.csv.gz');save(domain,'domains.csv')
    save(st.query("plan=='all' and route=='cross' and target=='both'"),'primary.csv')
    rep=allm[allm.plan=='repeat'].groupby(['route','target','kind','model']).agg(mean=('auc','mean'),sd=('auc','std'),minimum=('auc','min'),
        maximum=('auc','max'),delta=('delta','mean'),wins=('delta',lambda x:(x>0).sum())).reset_index()
    save(rep,'repeats.csv')
    print(len(st),len(out),len(rep))
if __name__=='__main__':run()

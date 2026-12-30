"""AUC, paired cluster bootstrap of score differences and decision accounting."""
from fit import O,load,pd,np,features,layers
from scipy.stats import rankdata
rng=np.random.default_rng(12507)
def auc(y,s):
    m=y.sum()
    return (rankdata(s)[y].sum()-m*(m+1)/2)/(m*(len(y)-m)) if 0<m<len(y) else np.nan
def comparison(y,s,u):
    # Pre-aggregate concordant pairs by two UIDs. Give all rows of a task the same bootstrap weight.
    labels,i=np.unique(u,return_inverse=True)
    k=len(labels);ip=i[y];ineg=i[~y]
    C=rng.multinomial(k,np.full(k,1/k),size=5000).astype(float)
    den=(C@np.bincount(ip,minlength=k))*(C@np.bincount(ineg,minlength=k))
    C=C[den>0];den=den[den>0]
    samples={}
    res=dict(valid_boot=len(den))
    for name,x in s.items():
        z=x[y,None]-x[None,~y]
        idx=ip[:,None]*k+ineg[None,:]
        mat=np.bincount(idx.ravel(),weights=((z>0)+.5*(z==0)).ravel(),minlength=k*k).reshape(k,k)
        assert np.isclose(mat.sum()/len(ip)/len(ineg),auc(y,x))
        samples[name]=((C@mat)*C).sum(1)/den
        res[name+'_lo'],res[name+'_hi']=np.quantile(samples[name],[.025,.975])
    for key in ['static','history']:
        delta=samples['dynamic']-samples[key]
        res['vs_'+key+'_lo'],res['vs_'+key+'_hi']=np.quantile(delta,[.025,.975])
    return res
def groups(x):
    for q in ['all','K','Q']:
        w=x if q=='all' else x[x['mode']==q]
        for kind in ['all','Pure','Mixed','Same']:
            g=w if kind=='all' else w[w.kind==kind]
            if len(g):yield q,kind,g
def evaluate():
    t,a=load()
    v=pd.read_csv(O/'predictions.csv.gz',low_memory=False)
    m=[];policy=[];preds=[]
    for (role,target,route),z in v.groupby(['group','target','route']):
        isanswer=role=='answer'
        pool=a if isanswer else t[t.role.eq(role)]
        g=z.merge(pool,on=['uid','point','mode','kind'],validate='1:1')
        assert len(g)==len(pool)
        subsets={'full':g,'adjacent':g[g.adjacent],'skipped':g[~g.adjacent],'joint_high':g[g.joint_high]}
        if not isanswer:
            for src in ('H64','H82'):
                if g.src.nunique()>1:subsets[src]=g[g.src==src]
            if role=='leader':
                for dom in ('math','code'):subsets[dom]=g[g.domain==dom]
                subsets['above30']=g[g.confident]
        else:
            subsets['exact']=g[g.exact.eq(True)]
            subsets['single']=g[g.single.eq(1)]
        for sub,zz in subsets.items():
            for q,k,x in groups(zz):
                if not len(x):continue
                meta=dict(role=role,target=target,route=route,subset=sub,quant=q,kind=k,n=len(x),tasks=x.uid.nunique())
                if isanswer:
                    for method in ('A','B','history','static','dynamic'):
                        take=np.repeat(method=='B',len(x)) if method in ['A','B'] else x[method].to_numpy()>0
                        y=x.delta.to_numpy()
                        policy.append(dict(**meta,method=method,choose=take.sum(),gain=(take&(y==1)).sum(),
                            harm=(take&(y==-1)).sum(),correct=int(x.goldA.sum()+(y*take).sum()),vs_B=int(-y[~take].sum())))
                    x=x[x.delta!=0]
                y=x[target].to_numpy()==1
                row=dict(**meta,used=len(y),positives=y.sum(),negative=len(y)-y.sum())
                for method in features:
                    if x[method].notna().all() and len(x):
                        score=x[method].to_numpy()
                        row[method]=auc(y,score)
                        if not isanswer: row['brier_'+method]=np.mean((y-score)**2)
                if 0<y.sum()<len(y):
                    row.update(vs_static=row['dynamic']-row['static'],vs_history=row['dynamic']-row['history'])
                    if (role in ['leader','answer'] and ((sub=='full' and (q=='all' or route=='cross')) or
                       (sub in ['adjacent','joint_high','above30'] and q=='all' and route=='cross'))):
                        row.update(comparison(y,{k:x[k].to_numpy() for k in ('history','static','dynamic')},x.uid.to_numpy()))
                m.append(row)
    u=pd.DataFrame(m)
    u.to_csv(O/'metrics.csv',index=False)
    p=pd.DataFrame(policy)
    p.to_csv(O/'policies.csv',index=False)
    print(u.query("subset=='full' and role=='leader' and target=='revised' and route=='cross'")[['quant','kind','n','positives','history','static','dynamic','vs_static','vs_static_lo','vs_static_hi']].round(4).to_string(index=False))
    print(p.query("subset=='full' and quant=='all' and kind=='all' and route=='cross'").to_string(index=False))
    y=t[t.role.eq('leader')]
    s=[]
    for label,x in [('all',y),('adjacent',y[y.adjacent]),('stable',y[y.joint_high]),('above30',y[y.confident])]:
        for q,k,g in groups(x):
            for l in layers:
                a=g[f'drift{l}']
                r=g.revised.eq(1)
                lo,hi=np.quantile(a,[.25,.75])
                s.append(dict(sample=label,quant=q,kind=k,layer=l,tasks=g.uid.nunique(),n=len(g),revised=r.sum(),
                    score_auc=auc(r.to_numpy(),a.to_numpy()),low_cut=lo,high_cut=hi,
                    low_n=(a<=lo).sum(),low_rate=r[a<=lo].mean(),high_n=(a>=hi).sum(),high_rate=r[a>=hi].mean(),
                    changed_median=a[r].median(),kept_median=a[~r].median()))
    pd.DataFrame(s).to_csv(O/'drift.csv',index=False)
if __name__=='__main__':evaluate()

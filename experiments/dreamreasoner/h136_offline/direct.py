"""Fixed order: force original value or permit the natural prediction on write."""
from fit import *
def correction(a):
    p=a.p.fillna(1).sort_values()
    a.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
    a.loc[a.p.isna(),'holm']=np.nan
    return a
def direct():
    c=pd.read_csv(D/'controls.csv').query('mapped==1')
    g=labs();v=decode(np.load(D/'hidden.npy'))
    rows=[]
    for r in c.itertuples():
        t=g.iloc[int(r.slot)]
        assert (r.uid,r.mode,r.kind)==(t.uid,t['mode'],t.kind)
        for side in ['a','b']:
            a=side=='a';p,q=(t.pa,t.pb) if a else (t.pb,t.pa)
            rows.append(dict(id=r.id,slot=int(r.slot),side=side,uid=r.uid,mode=r.mode,kind=r.kind,full=int(r.same_path),
                    keep=r.C if a else r.E,free=r.B if a else r.A,actual=r.C_forced if a else r.E_forced,
                    delta=(r.C-r.B if a else r.E-r.A),p=p,other=q,gap=p-q,rank=int(not a),pos=t.A if a else t.B,
                    distance=t.dist,step=t.step,masks=t.masks,mean=t['mean'],std=t['std'],depth=t.depth))
    d=pd.DataFrame(rows);assert (d[d.actual==0].delta==0).all()
    save(d,'controlled_tokens.csv')
    allpred=[];stats=[];models={}
    for scope,y in [('strict',d[d.full==1]),('extended',d)]:
        y=y.reset_index(drop=True).copy();a=y['rank'].values
        h=v[y.slot,a];other=v[y.slot,1-a]
        h=h/np.linalg.norm(h,axis=-1,keepdims=True)
        other=other/np.linalg.norm(other,axis=-1,keepdims=True)
        ks={}
        for i,l in enumerate([8,17,26,35]):
            mat=np.column_stack([h[:,i],other[:,i]]).astype(float)
            ks['L'+str(l)]=mat@mat.T/2
        ks['H']=np.mean(list(ks.values()),axis=0)
        x=y['p other gap rank pos distance step masks mean std depth'.split()].to_numpy(float)
        geom=(h*other).sum(-1)
        label=y.delta.to_numpy()
        u=np.array(sorted(y[y.delta!=0].uid.unique()));count=len(u)
        # Refit for every distinct task-sign pattern via linearity. Remove global sign symmetry.
        signs=np.where(((np.arange(2**(count-1))[:,None]>>np.arange(count))&1)==0,1,-1)
        sy=signs@((u[:,None]==y.uid.to_numpy(dtype=str))*label)
        assert np.array_equal(sy[0],label)
        for route in ['within_pool','cross']:
            n=len(y);matrices={}
            for uid in y.uid.unique():
                for m in ['Q','K']:
                    te=np.where((y.uid==uid)&(y['mode']==m))[0]
                    if not len(te):continue
                    tr=np.where((y.uid!=uid)&((y['mode']!=m) if route=='cross' else True))[0]
                    assert len(tr) and not set(y.uid[tr])&set(y.uid[te])
                    for tag,k in mats(x,geom,ks,tr).items():
                        k=k+1.
                        # Store the held-task linear map, including the ridge intercept kernel.
                        z=matrices.setdefault(tag,np.zeros((n,n)))
                        z[np.ix_(te,tr)]=np.linalg.solve(k[np.ix_(tr,tr)]+2*np.eye(len(tr)),k[np.ix_(tr,te)]).T
            for tag,z in matrices.items():
                models[f'{scope}_{route}_{tag}']=z
                raw=sy@z.T;pred=raw[0]
                allpred.append(y.assign(scope=scope,route=route,model=tag,score=pred))
                for q,k,t in [('All','All',y),('All','Pure',y[y.kind=='Pure']),('All','Mixed',y[y.kind=='Mixed']),*[(q,k,y[(y['mode']==q)&(y.kind==k)]) for q in ['Q','K'] for k in ['Pure','Mixed']]]:
                    ids=t[t.delta!=0].index.values;valid=t.loc[ids]
                    if not len(t):continue
                    stat=(raw[:,ids]*sy[:,ids]).sum(axis=1)
                    p=np.mean(abs(stat)>=abs(stat[0])-1e-12) if valid.uid.nunique()>=5 else np.nan
                    stats.append(dict(scope=scope,route=route,model=tag,mode=q,kind=k,n=len(t),changed=int(t.actual.sum()),tasks=valid.uid.nunique(),decisive=len(ids),
                        preserve=int((valid.delta==1).sum()),defer=int((valid.delta==-1).sum()),hit=int((label[ids]*pred[ids]>0).sum()),
                        auc=auc(label[ids]>0,pred[ids]),p=p,assignments=len(sy),score=stat[0]))
    save(pd.concat(allpred),'direct_predictions.csv.gz')
    a=pd.DataFrame(stats);primary=(a.scope=='strict')&(a['mode']=='All')&(a.kind=='All')
    b=pd.concat([correction(a[primary].copy()),correction(a[~primary].copy())])
    save(b,'direct_stats.csv');np.savez_compressed(D/'direct_models.npz',**models)
    print(b[primary.reindex(b.index)&b.model.isin(['K4','H','KH'])].round(4).to_string(index=False))
if __name__=='__main__':direct()

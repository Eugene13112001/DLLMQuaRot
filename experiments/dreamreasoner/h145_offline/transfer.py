from ridge import *
rng=np.random.default_rng(14504)
pred=[];models=[];perf=[];diff=[];bootstrap=[]
for scope,d in s.items():
 d=d.sort_values(['uid','mode']).reset_index(drop=True)
 add=lite if scope in ('summary','strict') else full
 if scope in ('hidden','motion'):
    add=lite+['avg8','avg17','avg26','avg35','hs_gap']
    if scope=='motion':add=add+['drift8','drift17','drift26','drift35']
 cols={'control':controls,'local':controls+local,'history':controls+add,'combined':controls+local+add}
 X={k:d[v].to_numpy(float) for k,v in cols.items()}
 assert all(np.isfinite(v).all() for v in X.values())
 y=d.delta.to_numpy(float)
 u,ix=np.unique(d.uid,return_inverse=True)
 for m in ['Q','K']:
    for route in ['cross','within','both']:
        folds=list(runs(d,route,m))
        test=np.where(d['mode'].eq(m))[0]
        r=d.loc[test,['key','uid','mode','bench','delta','native','h17']].copy()
        r['scope']=scope;r['route']=route
        info=dict(scope=scope,mode=m,route=route)
        for k,x in X.items():
            for tr,te,f in folds:
                b=fit(x[tr],y[tr],np.ones(len(tr)))
                models.append(dict(**info,model=k,fold=f,train_n=len(tr),test_n=len(te),
                    train_sha=hashlib.sha256('\n'.join(d.key.iloc[tr]).encode()).hexdigest(),intercept=b[0],**dict(zip(cols[k],b[1:]))))
                r.loc[te,'fold']=f
                r.loc[te,k]=b[0]+x[te]@b[1:]
            p=r[k].to_numpy();t=y[test]
            assert np.isfinite(p).all()
            perf.append(dict(**info,model=k,n=len(test),chosen=sum(p>0),changed=sum(t!=0),
               fixed=sum((p>0)&(t>0)),spoiled=sum((p>0)&(t<0)),auc=auc(t,p),mse=np.mean((p-t)**2),
               mean_pp=100*np.mean((p>0)*t),all_h17_pp=100*t.mean(),vs_all_pp=-100*np.mean((p<=0)*t)))
        pred.append(r)
        if route!='cross':continue
        obs=paired(r)
        boot=[]
        # Resample entire tasks including both quantizers, refit all models in their original folds.
        for rep in range(1200):
            w=np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[ix]
            z=np.repeat(test,w[test])
            p=predict(X['combined'],y,folds,w)[z];q=predict(X['local'],y,folds,w)[z]
            t=y[z];b=auc(t,p)
            boot.append([b,b-auc(t,q),100*np.mean((p>0)*t),100*np.mean(((p>0)*1.-(q>0))*t),-100*np.mean((p<=0)*t),np.mean((p-t)**2-(q-t)**2)])
        labels=['auc','gain_auc','vs_native_pp','vs_local_pp','vs_h17_pp','mse_diff']
        bootstrap.append(pd.DataFrame(boot,columns=labels).assign(**info))
        for name,val,v in zip(labels,obs,np.array(boot).T):
            lo,hi=np.nanpercentile(v,[2.5,97.5])
            se=np.nanstd(v,ddof=1)
            diff.append(dict(**info,metric=name,estimate=val,lo=lo,hi=hi,se=se,
              p=2*stats.norm.sf(abs(val-(.5 if name=='auc' else 0))/se) if se else np.nan))
        print(scope,m,len(test),obs.round(4),flush=True)
save(pd.concat(pred),'predictions.csv.gz')
save(models,'models.csv.gz');save(perf,'performance.csv')
save(pd.concat(bootstrap),'task_refits.csv.gz')
t=pd.DataFrame(diff)
t['family']=np.where(t.scope.eq('raw')&t.metric.isin(['gain_auc','vs_h17_pp','vs_local_pp']),'transfer6','secondary')
t['holm']=t.groupby('family').p.transform(holm)
save(t,'transfer_tests.csv')
print(t.nsmallest(4,'p').round(4).to_string(index=False))

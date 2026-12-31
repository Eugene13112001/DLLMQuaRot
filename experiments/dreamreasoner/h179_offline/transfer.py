"""Frozen K4-only histogram; split on task across all sources and quantizers."""
from common import *
rng=np.random.default_rng(17903)
a=pd.read_csv(O/'panel.csv.gz',usecols='index src uid mode g qmax masks primary fold Y'.split())
a=a[a.primary].reset_index(drop=True)
b=read('eligible_gz')
b['fold']=b.uid.map(a.drop_duplicates('uid').set_index('uid').fold)
b['index']=b.index
p=np.load(O/'reverse_top2.npz')['p']
b['g']=np.log(p[:,0,0]/p[:,1,0])
b['m']=np.log(p[:,0,0]/p[:,0,1])
b['qmax']=p[:,0,0]
b['Y']=b.definite
edges=dict(g=[.01,.03,.07,.15,.3,.6],qmax=[.2,.4,.6,.8],masks=[5,12],m=[.05,.2,.6,1.5])
record('bins',edges)
tests=[];metrics=[];tasks=[];slices=[];models={};preds={};splits=[]
for name,d,features,C in [('TP',a,['g','qmax','masks'],4),('R',b,['g','qmax','m'],2),
                          ('RgivenT',b[b['T']==1].reset_index(drop=True),['g','qmax','m'],2)]:
    assert not d.fold.isna().any()
    y=d.Y.to_numpy(int);mode=d['mode'].values;fold=d.fold.values
    idx=np.zeros(len(d),int);L=1
    for f in features:
        idx=idx*(1+len(edges[f]))+np.digitize(d[f],edges[f])
        L*=1+len(edges[f])
    preds[name+'_index']=d['index'].values
    preds[name+'_bin']=idx
    for train in modes:
        prob=np.zeros((len(d),C));ref=prob.copy()
        for k in range(5):
            fit=(mode==train)&(fold!=k);te=fold==k
            assert not set(d.uid[fit])&set(d.uid[te])
            cnt=np.bincount(idx[fit]*C+y[fit],minlength=L*C).reshape(L,C)
            prior=(cnt.sum(0)+.5)/(fit.sum()+.5*C)
            tab=(cnt+20*prior)/(cnt.sum(1,keepdims=True)+20)
            models[f'{name}_{train}_{k}']=tab
            models[f'{name}_{train}_{k}_counts']=cnt
            prob[te]=tab[idx[te]];ref[te]=prior
            splits.append(dict(model=name,train=train,fold=k,ntrain=fit.sum(),ntest=te.sum(),
                tasks=d.uid[fit].nunique(),validation=d.uid[te].nunique(),overlap=0))
        assert np.allclose(prob.sum(1),1) and prob.min()>0
        preds[name+'_'+train]=prob
        loss=lambda t:-np.log(t[np.arange(len(y)),y])
        ll=loss(prob);const=loss(ref)
        vals=dict(prior=const-ll)
        event=dict(R=(y,prob[:,1]))
        if C==4:
            t=prob[:,2:].sum(1);r=prob[:,1]+prob[:,3]
            ind=np.stack([(1-t)*(1-r),(1-t)*r,t*(1-r),t*r],1)
            vals['independent']=loss(ind)-ll
            event=dict(T=(y>=2,t),P=(y%2,r),both=(y==3,prob[:,3]))
        for target in modes:
            test=mode==target
            base=dict(model=name,train=train,target=target)
            tab=d.loc[test,['src','uid']].copy()
            tab['logloss']=ll[test]
            for f,v in vals.items():tab[f]=v[test]
            tt=tab.groupby('uid').mean(numeric_only=True)
            tasks.append(tt.reset_index().assign(**base))
            slices.append(tab.groupby('src').mean(numeric_only=True).reset_index().assign(**base))
            for f in vals:tests.append(dict(**base,baseline=f,**paired(tt[f].values,rng)))
            row=dict(**base,n=test.sum(),tasks=len(tt),loss=tt.logloss.mean(),step_loss=ll[test].mean())
            for key,(truth,score) in event.items():
                row['auc_'+key]=auc(truth[test],score[test])
                row['pred_'+key]=score[test].mean()
                row['obs_'+key]=truth[test].mean()
            metrics.append(row)
t=holm(pd.DataFrame(tests))
save(t,'transfer_tests');save(metrics,'transfer_scores');save(splits,'splits')
save(pd.concat(tasks),'transfer_tasks');save(pd.concat(slices),'transfer_sources')
np.savez_compressed(O/'models.npz',**models)
np.savez_compressed(O/'oof.npz',**preds)
print(t[t.train!=t.target][['model','train','target','baseline','diff','lo','hi','holm']].round(6))

"""Nested learning curves on H129. Only pre-intervention inputs enter the design."""
from features import D,inputs,make,save,single_data,auxiliary_features,auxdesign
from scipy.linalg import solve
import numpy as np,pandas as pd,hashlib,json,sys,scipy,platform
BASE=[16,32,64,96,128,'full']
PLANS=dict(all=BASE,top2=[16,32,'matched',64,96,128,'full'],strict=[16,32,'full'],
           pure=[16,32,64,128,'full'],mixed=[4,8,16,'full'],signed=BASE,
           pooled=[16,32,64,128,256,384,'full'],repeat_all=[16,64,'full'],repeat_top2=[16,64,'full'],
           single=[128,1024,8192,'full'],same32=[32,64,96])
def same_tasks(rows,t,seed,f,q):
    rng=np.random.default_rng(seed*100+2*f+int(q=='K'))
    uid=t.uid.values
    for _ in range(500):
        chosen=rng.choice(np.unique(uid[rows]),32,replace=False)
        r=rows[np.isin(uid[rows],chosen)]
        if len(r)>=96:
            first=np.unique(uid[r],return_index=True)[1]
            return np.r_[r[first],np.delete(r,first)]
    raise ValueError('Insufficient pairs')
def masks(t):
    link=((t.left==t.key)&(t.ln==t.n))|((t.right==t.key)&(t.rn==t.n))
    return dict(all=np.ones(len(t),bool),top2=t.top2.values,strict=(t.exact&t.aligned&t.top2&link).values,
                pure=t.kind.eq('Pure').values,mixed=t.kind.eq('Mixed').values,signed=t.bound.ne(0).values)
def seeds(plan):
    return range(13101,13111) if plan.startswith('repeat') else range(13001,13006 if plan=='single' else 13021)
def split(t,seed):
    if seed<13100:return t.fold.to_numpy()
    a=np.random.default_rng(seed+10000).permutation(t.uid.unique())
    return t.uid.map(dict(zip(a,np.arange(len(a))%5))).to_numpy()
def learn():
    for k,h in json.loads((D/'inputs.json').read_text()).items():
        if k!='fit.py': assert hashlib.sha256((D/k).read_bytes()).hexdigest()==h
    t,v,n,dr,sim=inputs()
    s,aux=single_data()
    a0,a1=[auxiliary_features(t,n,dr,sim,i) for i in [0,1]]
    X=make(t,v,n,dr,sim)
    ker=np.stack([z@z.T for z in [X[k].astype('f').astype(float) for k in 'ACG']])
    picks=masks(t)
    y=t.bound.to_numpy(float)
    log=[]
    for plan,levels in PLANS.items():
        one=plan=='single'
        pool=plan=='pooled'
        repeat=plan.startswith('repeat')
        data=s if one else t
        pick=np.ones(len(data),bool) if pool or one else picks['top2' if plan=='same32' else plan.removeprefix('repeat_')]
        runs=list(seeds(plan))
        scores=np.full((len(runs),len(levels),1 if pool else 2,len(t),1 if one else 3),np.nan)
        train=[];params=[];splits=[];scalers=[]
        for i,seed in enumerate(runs):
            fold=split(t,seed)
            splits.append(fold)
            perm=np.random.default_rng(seed).permutation(len(data))
            for f in range(5):
                te=np.where(fold==f)[0]
                outside=(s.fold.to_numpy() if one else fold)!=f
                for q in (['both'] if pool else ['Q','K']):
                    avail=outside&((data['mode'].values==q)|pool)
                    rows=perm[(avail&pick)[perm]]
                    if plan=='same32': rows=same_tasks(rows,t,seed,f,q)
                    rt=np.zeros(len(te),int) if pool else (t['mode'].values[te]!=q).astype(int)
                    assert not set(t.uid.values[te])&set(data.uid.values[rows])
                    for j,lv in enumerate(levels):
                        if lv=='full':
                            if i and not repeat:continue
                            tr=np.sort(rows)
                        else:
                            size=(avail&picks['strict']).sum() if lv=='matched' else lv
                            tr=rows[:size]
                            assert len(tr)==size,(plan,seed,f,q,size,len(tr))
                        if one:
                            mu=aux[tr].mean(0);sd=aux[tr].std(0).clip(min=1e-8)
                            z=auxdesign(aux[tr],mu,sd)
                            w=solve(z.T@z+100*np.eye(z.shape[1]),z.T@s.loss.values[tr],assume_a='pos')
                            pred=((auxdesign(a0[te],mu,sd)-auxdesign(a1[te],mu,sd))@w)[:,None]
                            scalers.append([mu,sd]);params.append(w)
                        else:
                            pred=[];alpha=[]
                            for k in ker:
                                z=k[np.ix_(tr,tr)]
                                z.flat[::len(z)+1]+=np.trace(z)/len(tr)
                                w=solve(z,y[tr],assume_a='pos')
                                alpha.append(w);pred.append(k[np.ix_(te,tr)]@w)
                            pred=np.stack(pred,axis=1)
                            params.append(np.stack(alpha))
                        scores[i,j,rt,te,:]=pred
                        log.append(dict(plan=plan,index=len(train),seed=seed,fold=f,source=q,level=str(lv),pairs=len(tr),
                                        tasks=len(np.unique(data.uid.values[tr])),known=-1 if one else np.count_nonzero(y[tr]),
                                        mixed=-1 if one else picks['mixed'][tr].sum(),positive=-1 if one else (y[tr]>0).sum()))
                        train.append(tr)
            if i and not repeat and levels[-1]=='full':scores[i,-1]=scores[0,-1]
        assert np.isfinite(scores).all()
        offsets=np.r_[0,np.cumsum(list(map(len,train)))]
        np.savez_compressed(D/(plan+'.npz'),train=np.concatenate(train).astype('i'),offsets=offsets,
                            weights=np.stack(params) if one else np.concatenate(params,axis=1),
                            scales=np.array(scalers),fold=np.array(splits,dtype='b'),scores=scores,
                            seeds=runs,levels=np.array(levels,dtype=str),models=list('I' if one else 'ACG'))
        print(plan,len(train),'fits x',scores.shape[-1],flush=True)
    save(log,'fits.csv')
    (D/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,plans=PLANS),indent=2))
if __name__=='__main__':learn()

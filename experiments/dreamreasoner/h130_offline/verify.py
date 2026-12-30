from learn import *
from evaluate import auc
def check():
    for k,h in json.loads((D/'inputs.json').read_text()).items():
        if k!='fit.py': assert hashlib.sha256((D/k).read_bytes()).hexdigest()==h
    t,v,n,dr,sim=inputs()
    s,aux=single_data()
    a0,a1=[auxiliary_features(t,n,dr,sim,i) for i in [0,1]]
    X=make(t,v,n,dr,sim)
    ker=np.stack([z@z.T for z in [X[k].astype('f').astype(float) for k in 'ACG']])
    picks=masks(t)
    meta=pd.read_csv(D/'fits.csv')
    old=pd.read_csv(D/'predictions.csv.gz')
    strict=pd.read_csv(D/'strict_predictions.csv')
    metrics=pd.read_csv(D/'metrics.csv.gz')
    assert t.uid.nunique()==74 and t.state.nunique()==554
    assert (t.bound!=0).sum()==442 and len(s)==81803 and not t.duplicated(['state','A','B']).any()
    assert picks['strict'].sum()==140 and picks['top2'].sum()==476
    maxerr=0;ref=0;total=0;replayed=0
    for plan in PLANS:
        k=dict(np.load(D/(plan+'.npz'),allow_pickle=False))
        m=meta[meta.plan==plan]
        one=plan=='single';data=s if one else t
        pick=np.ones(len(data),bool) if plan=='pooled' or one else picks['top2' if plan=='same32' else plan.removeprefix('repeat_')]
        assert len(m)==len(k['offsets'])-1 and np.isfinite(k['scores']).all()
        cnt=np.zeros(k['scores'].shape[:-1],dtype=np.uint8)
        nested={}
        for i,seed in enumerate(k['seeds']):
            assert np.array_equal(k['fold'][i],split(t,seed))
        for r in m.itertuples():
            i=r.index;j=list(k['seeds']).index(r.seed);lv=list(k['levels']).index(r.level)
            sl=slice(*k['offsets'][i:i+2]);tr=k['train'][sl]
            te=np.where(k['fold'][j]==r.fold)[0]
            assert len(np.unique(tr))==len(tr)==r.pairs and pick[tr].all()
            assert r.source=='both' or (data['mode'].values[tr]==r.source).all()
            assert not set(t.uid.values[te])&set(data.uid.values[tr])
            assert plan!='same32' or len(np.unique(t.uid.values[tr]))==32
            if r.level=='matched':
                assert len(tr)==np.sum(picks['strict']&(t['mode'].values==r.source)&(t.fold.values!=r.fold))
            if r.level=='full':
                outside=(data.fold.values if one else k['fold'][j])!=r.fold
                assert len(tr)==np.sum(outside&pick&((data['mode'].values==r.source)|(r.source=='both')))
            else:
                if r.level!='matched':assert len(tr)==int(r.level)
                nested.setdefault((j,r.fold,r.source),[]).append(tr)
            if one:
                pred=((auxdesign(a0[te],*k['scales'][i])-auxdesign(a1[te],*k['scales'][i]))@k['weights'][i])[:,None]
            else:
                pred=np.einsum('mij,mj->im',ker[:,te[:,None],tr],k['weights'][:,sl])
            rt=(t['mode'].values[te]!=r.source).astype(int) if r.source!='both' else np.zeros(len(te),int)
            maxerr=max(maxerr,float(abs(pred-k['scores'][j,lv,rt,te,:]).max()))
            cnt[j,lv,rt,te]+=1
            total+=len(k['models']);replayed+=pred.size
        for seq in nested.values():
            seq.sort(key=len)
            for x in seq:assert np.array_equal(x,seq[-1][:len(x)])
        if 'full' in k['levels'] and not plan.startswith('repeat'):
            assert (k['scores'][:,-1]==k['scores'][0,-1]).all()
            cnt[1:,-1]=cnt[0,-1]
        assert (cnt==1).all()
        if plan in ['all','pooled','single','strict','top2']:
            for i,route in enumerate(['pooled'] if plan=='pooled' else ['within','cross']):
                if plan in ['top2','strict'] and not i:continue
                a=strict[strict.fit==plan] if plan in ['strict','top2'] else old[old.route==route]
                ref=max(ref,float(abs(a[k['models']].values-k['scores'][0,-1,i,a.row,:]).max()))
        print(plan,len(m),flush=True)
    assert maxerr<1.e-9 and ref<1.e-5
    b=pd.read_csv(D/'bootstrap.csv')
    assert len(b.dropna(subset=['holm']))==18
    for r in b.itertuples():
        plan,lv,model=r.left.split('/')
        test=plan if plan in ('pure','mixed') else r.test
        m=metrics[(metrics.plan==plan)&(metrics.level==lv)&(metrics.model==model)&(metrics.target==r.target)&(metrics.route=='cross')&(metrics.kind==r.kind)&(metrics.test==test)]
        assert abs(m['auc' if r.endpoint=='bound' else 'auc_delta'].mean()-r.auc)<1e-8
    res=dict(fits=len(meta),models=total,scores_replayed=replayed,maxerr=maxerr,max_H129_difference=ref,metrics=len(metrics),bootstrap=len(b),inputs='OK',nested='OK',task_overlap=0)
    print(res)
    (D/'validation.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':check()

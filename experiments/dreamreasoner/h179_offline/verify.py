"""Independent checks of stored counts, OOF predictions and a common-task split."""
from common import *
rng=np.random.default_rng(17905)
a=pd.read_csv(O/'panel.csv.gz',usecols='index uid src mode primary fold strict Y'.split())
b=read('eligible_gz')
b['fold']=b.uid.map(a.drop_duplicates('uid').set_index('uid').fold)
b['Y']=b.definite
assert len(a)==721084 and a.primary.sum()==663086 and a.groupby('uid').fold.nunique().max()==1
assert len(b)==48310 and ((b.definite>0)==((b.q_first>b.other)&(b.other>b.upper))).all()
for f in ['panel_inputs','comp_inputs']:
    for k,h in json.loads((O/(f+'.json')).read_text()).items():assert sha(Path(k))==h
t=read('comp_tests')
for _,r in t.query("scope=='all' and endpoint=='confirmed'").iterrows():
    c=b.groupby(['uid','mode'])[[r.den,'definite']].sum()
    c=(c.definite/c[r.den]).unstack().dropna()
    assert len(c)==r.tasks and np.isclose((c.K-c.Q).mean(),r['diff'])
lp=read('lp')
assert len(lp)==384 and lp.lp.eq(lp.formula).all()
w=np.load(O/'bands.npz');bt=read('bounds')
for key in ['BF','K4']:
    q=w[key]
    assert q.shape==(5,671054 if key=='BF' else 48005,4) and (q[:,:,0]==2).all()
    assert (q[:,:,3]<=q[:,:,1]).all() and (np.diff(q,axis=0)>=0).all()
    assert (bt.n==bt.excluded+bt.unknown+bt.attainable).all()
    if key=='BF':
        assert np.array_equal(w[key+'_index'],a.index[a.strict])
        assert (q[:,:,2:]<2).all()
assert len(t)==51 and read('transfer_tests').shape[0]==16
pred=np.load(O/'oof.npz');fit=np.load(O/'models.npz')
pairs=[];sensitivity=[]
for name,base in [('TP',a),('R',b),('RgivenT',b)]:
    z=base.loc[pred[name+'_index']].reset_index(drop=True)
    if name=='TP':assert z.primary.all()
    if name=='RgivenT':assert z['T'].eq(1).all()
    ix=pred[name+'_bin']
    for train in modes:
        pr=pred[name+'_'+train];C=pr.shape[1]
        assert np.allclose(pr.sum(1),1)
        for k in range(5):
            test=z.fold==k;tr=(z['mode']==train)&~test
            assert not set(z.uid[test]).intersection(z.uid[tr])
            tab=fit[f'{name}_{train}_{k}']
            cnt=fit[f'{name}_{train}_{k}_counts']
            check=np.bincount(ix[tr]*C+z.Y[tr].values,minlength=cnt.size)
            assert np.array_equal(cnt.ravel(),check)
            assert np.array_equal(pr[test],tab[ix[test]])
        if name!='TP':continue
        # A single fifth with matched UIDs, trained on the other four. No CV overlap.
        target='K' if train=='Q' else 'Q'
        common=set(z.uid[z['mode']=='K'])&set(z.uid[z['mode']=='Q'])
        mask=z.uid.isin(common)&(z['mode']==target)
        for scope,m in [('common',mask),('single_split',mask&(z.fold==0))]:
            s=pr[m];Y=z.Y[m].to_numpy();u=z.uid[m].to_numpy()
            pt=s[:,2:].sum(1);po=s[:,1::2].sum(1)
            joint=s[np.arange(len(s)),Y]
            independent=np.where(Y>=2,pt,1-pt)*np.where(Y%2,po,1-po)
            gain=pd.Series(np.log(joint/independent),index=u).groupby(level=0).mean()
            pairs.append(dict(scope=scope,train=train,target=target,n=len(s),auc_T=auc(Y>=2,pt),
                auc_P=auc(Y%2,po),obs_T=(Y>=2).mean(),pred_T=pt.mean(),**paired(gain.values,rng)))
            sensitivity.extend(dict(scope=scope,train=train,uid=k,gain=v) for k,v in gain.items())
summary=holm(pd.DataFrame(pairs))
save(summary,'transfer_matched');save(sensitivity,'matched_tasks')
print(summary.round(6).to_string(index=False))
record('validation',dict(rows=len(a),primary=int(a.primary.sum()),matched=len(b),lp=len(lp),lp_failures=0,
     models=len(fit.files)//2,fold_overlap=0,grid=w['grid'].tolist(),numpy=np.__version__,pandas=pd.__version__))
print('All checks passed')

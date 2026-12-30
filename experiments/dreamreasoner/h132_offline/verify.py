"""Independent checks for archived inputs, weights, splits and metrics. Run without -O."""
from fit import *
def verify():
    t,v=load()
    assert v.shape==(745,2,4,4096) and t.state.is_unique and t.uid.nunique()==259
    assert (t.seen_task==t.uid.isin(t[t.origin=='H130'].uid)).all()
    assert len(t[~t.seen_task])==255 and t[~t.seen_task].uid.nunique()==185
    assert set(t.bound)=={-1,0,1} and (t.bound!=0).sum()==564
    data=pd.read_csv(D/'scores.csv.gz')
    assert not data.duplicated(['row','route','plan','seed']).any()
    assert len(data)==29013 and len(data.query("plan=='all'"))==745*3
    axis=pd.read_csv(D/'axis_training.csv.gz')
    assert not set(axis.uid)&set(t.uid) and (axis.split=='train').all() and (axis.src=='H64').all()
    log=pd.read_csv(D/'fits.csv')
    tags=set();mx=0;asym=0
    for src in sources:
        ax=np.load(D/f'axes_{src}.npz')
        assert np.array_equal(ax['train'],axis.loc[(axis['mode']==src)|(src=='both'),'row'])
        assert ax['w'].shape==(4,4096,2) and ax['top'].shape==(4,32)
        ft=features(t,v,src);rv=features(t,v,src,rev=True)
        for k in models:asym=max(asym,abs(ft[k]+rv[k]).max())
        assert asym<1.e-6
        for plan,seed,f,train,test in splits(t):
            tag=f'{plan}_{seed}_{src}_{f}'
            tr=np.where(train&((src=='both')|(t['mode'].values==src)))[0]
            te=np.where(test)[0]
            assert not set(t.uid.iloc[tr])&set(t.uid.iloc[te])
            tags.add(tag)
            z=data[data.id==tag].sort_values('row')
            assert np.array_equal(z.row,te)
            assert all(np.array_equal(z[c],t[c].iloc[te]) for c in ['uid','mode','kind','bound','origin'])
            assert np.array_equal(z.route,np.where(src=='both','pooled',np.where(z['mode']==src,'within','cross')))
            with np.load(D/'models'/(tag+'.npz'),allow_pickle=False) as u:
                assert np.array_equal(u['train'],tr) and np.array_equal(u['test'],te)
                for k in models:
                    beta=u[k];assert np.isfinite(beta).all()
                    mx=max(mx,abs(ft[k][te]@beta-z[k].values).max())
    assert mx<1e-9 and tags==set(log.id)==set(data.id)=={p.stem for p in (D/'models').glob('*.npz')} and len(tags)==213
    ref=np.load(D/'h130_scores.npy')
    err=max(abs(data.query("plan=='h130' and route==@route").sort_values('row')[['scalar','L8','A']].values-ref[i]).max() for i,route in enumerate(['within','cross']))
    assert err<1.e-9
    prim=pd.read_csv(D/'primary.csv');z=data.query("plan=='all' and route=='cross' and bound!=0")
    for p in prim.itertuples():
        s=z[(p.kind=='All')|(z.kind==p.kind)]
        a=s.loc[s.bound==1,p.model].to_numpy();b=s.loc[s.bound==-1,p.model].to_numpy()
        d=a[:,None]-b[None,:]
        assert abs(((d>0)+.5*(d==0)).mean()-p.auc)<1e-10
    assert prim.holm18.count()==18 and prim.holm21.count()==21
    refit=pd.read_csv(D/'refit.csv')
    chk=prim.merge(refit,on=['kind','model'],validate='1:1')
    assert len(chk)==21 and np.allclose(chk.auc_x,chk.auc_y)
    b=np.load(D/'bootstrap.npz')
    assert b['auc'].shape==(2501,3,7) and np.isfinite(b['auc']).all() and (b['counts'].sum(1)==259).all()
    assert np.allclose(b['auc'][0].ravel(),refit.auc)
    summary=dict(rows=len(t),signed=564,tasks=259,unseen_pairs=255,bundles=len(tags),models=len(tags)*len(models),
                 main_models=len(tags)*7,scores=len(data)*len(models),max_score_error=float(mx),max_reversal_error=float(asym),
                 h130_max_error=float(err),auc_checked=len(prim),bootstrap_refit=2500,task_leaks=0)
    print(summary)
    (D/'validation.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':verify()

"""Independent checks for model replay, task exclusion and answer accounting."""
from train import O, M, infer, np, pd, hashlib, json
from scipy.stats import mannwhitneyu

def read(name):return pd.read_csv(O/name,low_memory=False)
d=read('pairs.csv.gz').set_index('id',drop=False)
p=read('predictions.csv.gz')
b=read('H123B_frozen.csv')
v=read('sensitivity_predictions.csv.gz')
allp=pd.concat([p,b],ignore_index=True)
assert len(p[p.split!='held26'])==len(d)*9+int(d.hh.sum())*3
assert len(b)==1728 and b.fid.nunique()==192 and set(b.uid).isdisjoint(d.uid)
assert not set(b.columns)&{'goldA','goldB','delta','revision_A','need_E','C','E'}
assert b.groupby('fid').size().eq(9).all()
assert d.index.is_unique and d.loc[d.source=='H123A'].delta.sum()==11
assert set(d[d.source=='H123A'].fid)==set(d[d.source=='H94'].fid)
seen=set()
for folder,z in [(M,allp),(O/'sensitivity',v)]:
    for f in folder.glob('*.npz'):
        with np.load(f,allow_pickle=False) as t: model=dict(t)
        g=z[z.model==f.stem]
        tt=d.loc[model['train_ids']]
        assert set(tt.uid)==set(model['train_uids']) and (tt.source=='historical').all()
        assert tt.delta.notna().all() and set(tt.uid).isdisjoint(g.uid)
        assert not set(model['cols'])&{'kind','ref','goldA','goldB','delta','mode','source','uid','fid','bl','strict'}
        if not len(g):
            assert f.stem.endswith('_hidden') and f.stem.split('_')[0] in ('final','held26')
            continue
        seen.add(f.stem)
        if f.stem.startswith('held26_'):assert set(tt.uid).isdisjoint(d[d.source=='H123A'].uid)
        for route,rows in g.groupby('route'):
            if route=='cross': assert set(rows['mode']).isdisjoint(tt['mode'])
            if route=='within': assert set(rows['mode'])==set(tt['mode'])
        data=g if f.stem.startswith('final_') else d.loc[g.id]
        pred=infer(data,model)
        cols=['p_loss','p_tie','p_gain','score'] if folder==M else ['loss','tie','gain','score']
        assert np.allclose(pred,g[cols],atol=1.e-10,rtol=0)
        if folder==M:
            assert np.array_equal(pred[:,3]>0,g.delay)
            assert np.array_equal((pred[:,3]>0)&(pred[:,3]>=model['cut']),g.select30)
assert seen==set(allp.model)|set(v.model)
assert len(list(M.glob('*.npz')))==84 and len(list((O/'sensitivity').glob('*.npz')))==150
g=p[(p.source=='historical')&(p.route=='cross')&(p.method=='history')].merge(d.reset_index(drop=True)[['id','primary','goldA','goldB','delta']],on='id')
g=g[g.primary&g.delta.notna()]
a=g.score[g.delta==1]
h=g.score[g.delta==-1]
auc=mannwhitneyu(a,h).statistic/len(a)/len(h)
assert abs(auc-.4897)<.0001 and len(g)==1308
assert g.goldB.where(g.delay,g.goldA).sum()==804 and g.goldB.sum()==819 and g.goldA.sum()==791
rng=np.random.default_rng(12403)
rows=[]
for (method,route),z in v.groupby(['tag','route']):
    # Average probability of acting over five fixed fitted partitions. Same evaluation units, no pooling as independent.
    z=z.assign(choose=z.score>0).groupby(['uid','id','delta'],as_index=False).choose.mean()
    for name,threshold in [('A',0),('B',1)]:
        dif=z.delta*(z.choose-threshold)
        x=dif.groupby(z.uid).mean().to_numpy()
        lo,hi=np.percentile(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1),[2.5,97.5])
        hits=sum((np.abs((rng.integers(2,size=(2500,len(x)))*2-1)@x)>=abs(x.sum())-1.e-10).sum() for _ in range(20))
        rows.append(dict(method=method,route=route,baseline=name,task_n=len(x),mean_net=dif.sum(),
            mean_pp=x.mean()*100,lo=lo*100,hi=hi*100,p=(hits+1)/50001))
t=pd.DataFrame(rows)
t.to_csv(O/'sensitivity_tests.csv',index=False)
print(t.round(4).to_string(index=False))
valid=dict(models=234,replayed_models=len(seen),prediction_rows=len(allp)+len(v),uid_overlap=0,
           graded_primary=len(g),direct_auc=auc,blind_forks=b.fid.nunique(),blind_tasks=b.uid.nunique(),
           frozen_sha256=hashlib.sha256((O/'H123B_frozen.csv').read_bytes()).hexdigest())
(O/'validated.json').write_text(json.dumps(valid,indent=2))
print(valid)

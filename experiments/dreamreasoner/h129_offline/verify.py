from fit import D,M,fold,save
from predict import decode,predict
import numpy as np,pandas as pd,hashlib,sys,json,scipy,orjson
from scipy.stats import mannwhitneyu
def get(name):return pd.read_csv(D/name,low_memory=False)
d=get('dataset.csv.gz')
b=get('bilateral.csv.gz')
p=get('predictions.csv.gz')
s=get('single.csv.gz')
assert len(d)==572 and d.uid.nunique()==74 and len(set(d.slot))==len(d)
raw=np.load(D/'pairs_bf16.npy',allow_pickle=False)[d.slot.astype(int)]
support=decode(raw)[0]
assert len(p)==len(d)*3 and not p.duplicated(['row','route']).any()
assert set(p.model_id)==set(f.stem for f in M.glob('*.npz'))
assert np.array_equal(d.fold,d.uid.map(fold))
s['fold']=s.uid.map(fold)
pre='A B a_p0 b_p0 a0 b0 step bl masks'.split()
audit=[]
for key,g in p.groupby('model_id'):
    file=M/(key+'.npz')
    r,q,f=key.split('_')
    source='all' if r=='pooled' else q if r=='within' else ('Q' if q=='K' else 'K')
    with np.load(file,allow_pickle=False) as m:
        train=m['train'];test=m['test']
        assert np.array_equal(g.row,test)
        assert np.array_equal(train,np.flatnonzero((d.fold!=int(f))&((source=='all')|(d['mode']==source))))
        assert set(d.uid[test]).isdisjoint(d.uid[train])
        assert set(d.uid[test]).isdisjoint(s.uid[(s.fold!=int(f))&((source=='all')|(s['mode']==source))])
        assert d.fold[test].eq(int(f)).all()
        if r=='cross':assert set(d['mode'][test]).isdisjoint(d['mode'][train])
    a=d.iloc[test][pre]
    y=predict(file,raw[test],a,support)
    rev=a.rename(columns=dict(A='B',B='A',a0='b0',b0='a0',a_p0='b_p0',b_p0='a_p0'))
    ry=predict(file,raw[test,::-1],rev,support)
    err=abs(g[y.columns].values-y.values).max()
    odd=abs(y.values+ry[y.columns].values).max()
    assert err<.0002 and odd<.0002,(key,err,odd)
    audit.append(dict(model=key,rows=len(test),error=err,exchange=odd,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
save(audit,'model_audit.csv')
# Recalculate scores independently from ranks.
t=d.merge(p,on=['row','id','uid','mode','kind','fold'],suffixes=('_pos',''))
for o in get('primary.csv').itertuples():
    z=t[(t.route=='cross')&t['bound'].ne(0)&((t.kind==o.kind)|(o.kind=='all'))]
    a=z.loc[z['bound']>0,o.model];c=z.loc[z['bound']<0,o.model]
    assert len(z)==o.n and np.isclose(mannwhitneyu(a,c,method='asymptotic').statistic/len(a)/len(c),o.auc)
print('Verified all models',len(audit),'score errors',max(a['error'] for a in audit),'verified main AUCs',flush=True)
# Sensitivity: best available graded pair vs primary only. Never count branch replicates as new tasks.
cross=t[t.route=='cross'].copy()
gr=b[b.delta.notna()].sort_values(['primary','aligned','exact','clean','id'],ascending=[False]*4+[True]).drop_duplicates('slot')
z=cross.drop(columns=['delta']).merge(gr[['slot','delta','id']].rename(columns={'id':'grade_id'}),on='slot',validate='1:1')
save(z[['slot','id','grade_id','mode','uid','kind','delta']],'grade_links.csv')
extra=[]
for tag,u in [('best_grade',z),('top2_exact',cross[cross.top2&cross.exact&cross.aligned]),('top2',cross[cross.top2]),('all',cross)]:
    for mode in ('all','Q','K'):
        for kind in ('all','Pure','Mixed'):
            v=u[((u['mode']==mode)|(mode=='all'))&((u.kind==kind)|(kind=='all'))]
            for target in ['delta','bound']:
                e=v[v[target].abs()==1];a=e[target].eq(1)
                for name in 'ABCDEFGHIJ':
                    y=e[name]
                    auc=mannwhitneyu(y[a],y[~a],method='asymptotic').statistic/a.sum()/(~a).sum() if 0<a.sum()<len(a) else np.nan
                    extra.append(dict(sample=tag,q=mode,kind=kind,target=target,model=name,n=len(e),auc=auc,tasks=e.uid.nunique()))
save(extra,'additional.csv')
(D/'validation.json').write_text(json.dumps(dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,orjson=orjson.__version__,
    folds=len(audit),oof=len(p),outputs=20*len(p),direct=len(d),single=len(s),best_grade=len(z),seed=12901,
    data_sha={k:hashlib.sha256((D/k).read_bytes()).hexdigest() for k in ['inventory.csv','pairs_bf16.npy','dataset.csv.gz','single.csv.gz','predictions.csv.gz']}),indent=2))
print('All available grades',len(z),z.delta.value_counts().to_dict())

z=get('strict_predictions.csv')
extra=[]
for row in get('strict_models.csv').itertuples():
    f=D/'sensitivity_models'/row.name
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha
    tag,_,q,fold_id=f.stem.split('_')
    with np.load(f,allow_pickle=False) as mm:tr=mm['train'];te=mm['test']
    assert set(d.uid[tr]).isdisjoint(d.uid[te]) and (d['mode'][tr]!=q).all()
    g=z[z.fit==tag].set_index('row').loc[te]
    y=predict(f,raw[te],d.loc[te,pre])
    err=abs(g[y.columns].values-y.values).max()
    assert err<.0002
    extra.append(dict(name=row.name,error=err))
save(extra,'sensitivity_audit.csv')
print('Additional model bundles verified',len(extra))

"""Sensitivity to task partitions. AUC only compares pairs scored by the very same fitted model."""
from train import O,fit,infer,hashlib,np,pd
D=O/'sensitivity'
D.mkdir(exist_ok=True)
d=pd.read_csv(O/'pairs.csv.gz',low_memory=False)
d=d[d.source.eq('historical')&d.delta.notna()]
pred=[]
metrics=[]
def measure(g):
    num=den=0
    for _,a in g.groupby(['fold','mode']):
        x=a.score[a.delta==1].to_numpy()[:,None]-a.score[a.delta==-1].to_numpy()
        num+=(x>0).sum()+0.5*(x==0).sum()
        den+=x.size
    y=g.delta
    return dict(n=len(g),tasks=g.uid.nunique(),pairs=den,auc=num/den if den else np.nan,
        net=y[g.score>0].sum(),vs_B=-y[g.score<=0].sum())
for seed in range(1,6):
    fold=d.uid.map(lambda u:int(hashlib.sha256((f'H124-v{seed}|'+u).encode()).hexdigest(),16)%5)
    results=[]
    for f in range(5):
        for src in ['Q','K']:
            t=d[(fold!=f)&d['mode'].eq(src)]
            v=d[(fold==f)&d.primary]
            assert not set(t.uid)&set(v.uid)
            for tag in ['history','matched','hidden']:
                name='history' if tag=='matched' else tag
                g=t if tag=='history' else t[t.hh]
                use=v if tag=='history' else v[v.hh]
                mid=f'v{seed}_{f}_{src}_{tag}'
                model=fit(g,name)
                path=D/(mid+'.npz')
                np.savez_compressed(path,**model)
                with np.load(path,allow_pickle=False) as m:
                    p=infer(use,dict(m))
                    assert np.allclose(p,infer(use,model),atol=1.e-12)
                r=use[['id','uid','mode','kind','delta']].copy()
                r['seed']=seed
                r['model']=mid
                r['fold']=f
                r['tag']=tag
                r['route']=np.where(r['mode']==src,'within','cross')
                r[['loss','tie','gain','score']]=p
                results.append(r)
    u=pd.concat(results,ignore_index=True)
    for (a,b),g in u.groupby(['tag','route']):
        for k in ['all','Pure','Mixed']:
            sel=g if k=='all' else g[g.kind.eq(k)]
            for q in ['all','Q','K']:
                x=sel if q=='all' else sel[sel['mode'].eq(q)]
                if len(x): metrics.append(dict(seed=seed,tag=a,route=b,kind=k,quant=q,**measure(x)))
    pred.append(u)
    print('Split',seed,len(u),flush=True)
z=pd.concat(pred,ignore_index=True)
base=pd.read_csv(O/'predictions.csv.gz',low_memory=False)
s=z[(z.seed==1)&(z.tag!='matched')].merge(base[base.split!='held26'],left_on=['id','route','tag'],right_on=['id','route','method'],validate='1:1')
assert len(s)==3616 and np.allclose(s.score_x,s.score_y)
z.to_csv(O/'sensitivity_predictions.csv.gz',index=False)
a=pd.DataFrame(metrics)
a.to_csv(O/'robustness.csv',index=False)
print(a.query("kind=='all' and quant=='all'").groupby(['tag','route'])[['auc','vs_B']].agg(['min','median','max']))

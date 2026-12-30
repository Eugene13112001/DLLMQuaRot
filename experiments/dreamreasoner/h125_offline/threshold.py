"""Post-hoc shape check. Median and quartiles estimated solely on each training fold."""
from fit import *
from metrics import auc,comparison,groups
def main():
    t,_=load()
    l=t[t.role.eq('leader')].copy().reset_index(drop=True)
    l['fold']=l.uid.map(fold)
    out=[];records=[]
    for src in ['Q','K']:
        for f in [0,1,2,3,4,'final']:
            train=l[(l['mode']==src)&(l.fold!=f)]
            cols=[f'drift{i}' for i in layers]
            cuts=train[cols].quantile([.25,.5,.75]).to_numpy()
            tr=l.copy()
            for idx,cut in enumerate(cuts):
                for i,col in enumerate(cols): tr[f'bin{layers[i]}_{idx}']=(l[col]>cut[i]).astype(float)
            g=tr.loc[train.index]
            val=tr[(tr['mode']!=src)&(tr.fold==f)]
            row=val[['mode','uid','point','kind','revised','fold']].copy()
            for name,extra in [('median26',['bin26_1']),('quartiles',[c for c in tr if c.startswith('bin')])]:
                features[name]=base+current+extra
                m=fit(g,'revised',name)
                m['cuts']=cuts
                mid=f'threshold_{src}_{f}_{name}'
                path=M/(mid+'.npz')
                np.savez_compressed(path,**m)
                records.append(dict(model=mid,group='threshold',target='revised',method=name,train=src,fold=f,rows=len(g),tasks=g.uid.nunique(),tested=len(val),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if len(val):row[name]=infer(val,m)
            if len(val):out.append(row)
    u=pd.concat(out,ignore_index=True)
    v=pd.read_csv(O/'predictions.csv.gz')
    w=u.merge(v.query("group=='leader' and target=='revised' and route=='cross'")[['point','history','static','dynamic']],on='point',validate='1:1')
    w.to_csv(O/'threshold_predictions.csv',index=False)
    pd.DataFrame(records).to_csv(O/'threshold_models.csv',index=False)
    stats=[]
    for q,k,x in groups(w):
        y=x.revised.eq(1).to_numpy()
        for name in ['median26','quartiles']:
            r=comparison(y,dict(dynamic=x[name].to_numpy(),static=x.static.to_numpy(),history=x.history.to_numpy()),x.uid.to_numpy())
            stats.append(dict(quant=q,kind=k,n=len(x),method=name,auc=auc(y,x[name].to_numpy()),
                delta=auc(y,x[name].to_numpy())-auc(y,x.static.to_numpy()),lo=r['vs_static_lo'],hi=r['vs_static_hi']))
    a=pd.DataFrame(stats);a.to_csv(O/'threshold_metrics.csv',index=False)
    print(a[a['quant']=='all'].round(4).to_string(index=False))
if __name__=='__main__':main()

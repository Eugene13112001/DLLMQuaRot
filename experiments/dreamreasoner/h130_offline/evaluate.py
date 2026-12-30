from learn import D,PLANS,masks,save
from scipy.stats import rankdata
import numpy as np,pandas as pd
def auc(y,x):
    a=y==1;p=a.sum();b=(~a).sum()
    if not p*b:return np.full(len(x),np.nan)
    return (rankdata(x,axis=1)[:,a].sum(axis=1)-p*(p+1)/2)/(p*b)
def tests(plan):
    if plan=='same32':return ['top2']
    return {'strict':['strict'],'top2':['top2','strict'],'repeat_top2':['top2'],
            'pure':['pure'],'mixed':['mixed']}.get(plan,['all','top2','strict'] if plan in ('all','pooled') else ['all','top2'])
def evaluate():
    t=pd.read_csv(D/'dataset.csv.gz')
    y=t.bound.to_numpy();delta=t.delta.values
    pick=masks(t)
    meta=pd.read_csv(D/'fits.csv')
    out=[]
    for plan in PLANS:
        k=np.load(D/(plan+'.npz'))
        scores=k['scores']
        for route,x in zip(['pooled'] if plan=='pooled' else ['within','cross'],scores.transpose(2,0,1,4,3)):
            # Flatten seed, level, model dimensions for the rank computation.
            z=x.reshape(-1,len(t))
            for test in tests(plan):
                for kind in (['Pure'] if test=='pure' else ['Mixed'] if test=='mixed' else ['All','Pure','Mixed']):
                    for q in ['both','Q','K']:
                        sel=pick[test]&((t.kind.values==kind)|(kind=='All'))&((t['mode'].values==q)|(q=='both'))
                        p=sel&(y!=0)
                        a=z[:,p];b=y[p]
                        g=sel&np.isfinite(delta);changes=g&(delta!=0)
                        take=z[:,g]>0
                        wins=(take&(delta[g]==1)).sum(1)
                        loss=(take&(delta[g]==-1)).sum(1)
                        ix=pd.MultiIndex.from_product([k['seeds'],k['levels'],k['models']],names=['seed','level','model']).to_frame(index=False)
                        out.append(ix.assign(plan=plan,test=test,kind=kind,route=route,target=q,n=sel.sum(),known=p.sum(),tasks=t.uid[p].nunique(),
                            positive=(b>0).sum(),negative=(b<0).sum(),auc=auc(b,a),accuracy=((a>0)==(b>0)).mean(1),
                            auc_pos_all=auc(y[sel],z[:,sel]),graded=g.sum(),flips=changes.sum(),auc_delta=auc(delta[changes],z[:,changes]),
                            fixed=wins,spoiled=loss,net=wins-loss))
    df=pd.concat(out,ignore_index=True)
    save(df,'metrics.csv.gz')
    by=['plan','test','route','target','kind','model','level']
    s=df.groupby(by,sort=False).agg(n=('n','first'),known=('known','first'),tasks=('tasks','first'),positive=('positive','first'),negative=('negative','first'),
        mean=('auc','mean'),sd=('auc','std'),lo=('auc',lambda x:x.quantile(.1)),hi=('auc',lambda x:x.quantile(.9)),
        accuracy=('accuracy','mean'),auc_pos_all=('auc_pos_all','mean'),graded=('graded','first'),flips=('flips','first'),
        auc_delta=('auc_delta','mean'),fixed=('fixed','mean'),spoiled=('spoiled','mean'),net=('net','mean')).reset_index()
    save(s,'curves.csv')
    save(meta.groupby(['plan','level','source'],sort=False).agg(fits=('index','size'),minimum=('pairs','min'),maximum=('pairs','max'),
        avg=('pairs','mean'),tasks=('tasks','mean'),known=('known','mean'),mixed=('mixed','mean')).reset_index(),'counts.csv')
    print(len(df),len(s))
if __name__=='__main__':evaluate()

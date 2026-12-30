"""Apply out-of-task revision risk scores to forced-value comparisons, without fitting a cutoff."""
from fit import *
from itertools import product
g=pd.read_csv(D/'predictions.csv')
d=pd.read_csv(D/'controlled_tokens.csv').query("full==1").merge(g,on=['slot','uid','mode','kind'],suffixes=('','_order'),validate='m:1')
out=[];scores=[]
for route,tag in product(['pooled','cross'],['K4','H','KH']):
    a=d['side']=='a'
    z=d['id uid mode kind slot side actual delta fold'.split()].copy()
    z['score']=np.where(a,d[route+'_revA_'+tag],d[route+'_revB_'+tag])
    z['route']=route;z['model']=tag
    scores.append(z)
    for k,t in [('All',z),*z.groupby('kind')]:
        u=t[t.delta!=0]
        # Permute within-task signs only. Scores are frozen; no fitting on utility labels here.
        c=(u.score-u.score.mean())*u.delta
        b=c.groupby(u.uid).sum().to_numpy()
        v=np.array(list(product([-1,1],repeat=len(b))))@b
        out.append(dict(route=route,model=tag,kind=k,n=len(t),rev_auc=auc(t.actual,t.score),
            decisive=len(u),keep_auc=auc(u.delta>0,u.score),p_centered=np.mean(abs(v)>=abs(b.sum())-1e-10) if len(b)>=5 else np.nan))
save(pd.concat(scores),'bridge_predictions.csv');save(out,'bridge.csv')
print(pd.DataFrame(out).round(4).to_string(index=False))

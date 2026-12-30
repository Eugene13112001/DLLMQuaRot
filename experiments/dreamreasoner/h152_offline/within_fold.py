"""Avoid comparing scores from predictors trained on different folds."""
from prepare import *
t=pd.read_csv('states.csv.gz')
p=pd.read_csv('predictions.csv.gz')
t=t[t.conflict].copy()
rows=[]
for outcome,label in [('answer',t.delta),('direction',t.target),('any_change',t.a_changed|t.b_changed),('asymmetric',t.target.abs())]:
 for seed in ['14201','14202','14203']:
  for (q,k),r in t.groupby(['mode',seed]):
   for model in (['context','confidence','hidden','context_matched'] if outcome=='direction' else ['context']):
    y=label.loc[r.index]
    score=p.loc[r.index,outcome+'_'+model+'_transfer_'+seed]
    pos=score[y>0].dropna()
    neg=score[y<0 if outcome in ['direction','answer'] else y==0].dropna()
    diff=pos.to_numpy()[:,None]-neg.to_numpy()[None,:]
    rows.append(dict(outcome=outcome,model=model,seed=seed,mode=q,fold=k,pos=len(pos),neg=len(neg),pairs=diff.size,wins=(diff>0).sum()+.5*(diff==0).sum()))
v=pd.DataFrame(rows)
save(v,'within_fold.csv')
g=v.groupby(['outcome','model','seed'])[['wins','pairs']].sum()
g['auc']=g.wins/g.pairs
save(g.reset_index(),'within_summary.csv')
print(g.auc.unstack().round(3))

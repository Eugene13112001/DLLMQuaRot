"""Alternative aggregation of concordance. Equal UID weight and within-model comparisons."""
from learn import D,masks,save
import pandas as pd,numpy as np
t=pd.read_csv(D/'dataset.csv.gz')
m=masks(t)
out=[]
for plan in ['all','top2','same32','repeat_all','repeat_top2']:
    k=dict(np.load(D/(plan+'.npz')))
    test='all' if plan.endswith('all') else 'top2'
    for kind in ['All','Pure','Mixed']:
        sel=m[test]&((t.kind.values==kind)|(kind=='All'))&(t.bound.values!=0)
        a=np.flatnonzero(sel&(t.bound.values>0));b=np.flatnonzero(sel&(t.bound.values<0))
        w=1/t.uid.map(t.uid[sel].value_counts()).values
        w=w[a,None]*w[None,b]
        w/=w.sum()
        for i,seed in enumerate(k['seeds']):
            group=k['fold'][i]+5*t['mode'].eq('Q').values
            same=group[a,None]==group[None,b]
            for j,route in enumerate(['within','cross']):
                z=k['scores'][i,:,j,:,2]
                d=z[:,a,None]-z[:,None,b]
                score=(d>0)+.5*(d==0)
                for lv,c in zip(k['levels'],score):
                    out.append(dict(plan=plan,kind=kind,seed=seed,route=route,level=lv,
                                    auc=c.mean(),equal_task=(c*w).sum(),comparisons=same.sum(),
                                    same_model=c[same].mean() if same.any() else np.nan))
z=pd.DataFrame(out)
reference=pd.read_csv(D/'metrics.csv.gz').query("model=='G' and target=='both' and plan in @z.plan.values")
reference=reference[((reference.plan.str.endswith('all'))&(reference.test=='all'))|((~reference.plan.str.endswith('all'))&(reference.test=='top2'))]
u=z.merge(reference,on=['plan','kind','seed','route','level'],validate='one_to_one')
assert len(u)==len(z) and np.allclose(u.auc_x,u.auc_y)
save(z,'robust_seeds.csv.gz')
v=z.groupby(['plan','kind','route','level'],sort=False)[['auc','equal_task','same_model','comparisons']].mean().reset_index()
save(v,'robust.csv')
print(v.query("plan=='top2' and level in ['16','128','full']").round(4).to_string(index=False))

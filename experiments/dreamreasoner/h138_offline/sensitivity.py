"""Audit outcome attribution and robustness on paths preserving a local difference."""
from fit import *
v=read('joined_predictions.csv').merge(read('after_block.csv')[['id','path','first','common_steps','block_distance']],on='id',validate='1:1')
diff={i:(a,b) for i,a,b in lines('first_difference')}
rows=[]
for r in v.itertuples():
    if r.first=='chosen':
        x,y=diff[r.id]
        assert x[:6]==y[:6] and x[6]!=y[6]
        assert x[6]!=x[5] or y[6]!=x[5]
    if r.first=='identical_until_end':assert r.effect==0
for name,t in [('same',v[v.path=='same']),('different',v[v.path!='same']),('different_clean',v[(v.path!='same')&(v.free>=0)]),
               ('target',v[v.path=='target']),('other',v[v.path.isin(['partner','third'])]),('no_more',v[v.free==99999])]:
    for q,k,g in groups(t):
        u=g[g.effect!=0]
        for score in ['pool_plus','cross_plus','cross_risk_plus','low_p1']:
            f=-u.p1 if score=='low_p1' else u[score]
            rows.append(dict(scope=name,mode=q,kind=k,method=score,n=len(g),tasks=g.uid.nunique(),decisive_tasks=u.uid.nunique(),
                          helps=(g.effect>0).sum(),harms=(g.effect<0).sum(),ties=(g.effect==0).sum(),
                          auc=auc(u.effect,f),hits=((f>0)==(u.effect>0)).sum() if score in ['pool_plus','cross_plus'] else None))
t=pd.DataFrame(rows)
save(t,'sensitivity.csv')
print(t.query("mode=='All' and kind=='All' and method=='cross_plus'").round(4).to_string(index=False))
print('same block and subsequent selection mismatch',sum(v['first'].eq('chosen')&v.effect.ne(0)))

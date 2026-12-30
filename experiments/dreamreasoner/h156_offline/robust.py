from transfer import *
d=get('predictions.csv.gz')
assert tab.groupby('identity')[['first','flip_if_L','corrected_if_L','dependent']].nunique().max().max()==1
# Verify controls on independent subsets and compare with raw confidence of R.
out=[];preds=[]
for label in ['flip_if_L','dependent']:
 z=d[(d.label==label)&(d.route=='transfer')].copy()
 z['weak_R']=1-z.pR
 for target,test in z.groupby('mode'):
  for name,sub in [('unique',test),('without_top2',test[~test.uid.isin(tab[tab.representative].uid.value_counts().index[:2])]),('H200',test[test.platform=='H200']),('end',test[test.R>=24]),('verified_prompt',test[test.verified_prompt]),('all_records',test.merge(tab[['identity']],on='identity'))]:
   if sub[label].nunique()==2:
    for m in ['weak_R','decode','combined']:
     out.append(dict(sample=name,**metric(sub,m,label,'transfer',target)))
  preds.append(test)
save(out,'robustness.csv')
save(pd.concat(preds)[['row','uid','mode','pattern','label','weak_R','decode','syntax','combined','dependent','flip_if_L']],'transfer_scores.csv')
pre=[]
for i,r in orig.iterrows():
 v=arithmetic(r.pattern,r.operand)[0]
 right=dict(v)[r.operand]
 assert right==r.truth
 pre.append(dict(row=i,uid=r.uid,mode=r['mode'],pattern=r.pattern,left_proposal=r.operand,right_proposal=r.prior,computed_right=right,inconsistent=int(right!=r.prior)))
save(pre,'consistency.csv')
tab['inconsistent']=pd.DataFrame(pre).inconsistent
m=tab[tab.representative&tab.flip_if_L.notna()].copy()
save(m.groupby(['mode','inconsistent']).agg(n=('row','size'),tasks=('uid','nunique'),flips=('flip_if_L','sum'),fixed=('corrected_if_L',lambda x:(x==1).sum()),lost=('corrected_if_L',lambda x:(x==-1).sum())).reset_index(),'consistency_summary.csv')
save(m.groupby(['mode','dependent','unsupported']).agg(n=('row','size'),tasks=('uid','nunique'),flips=('flip_if_L','sum'),fixes=('corrected_if_L',lambda x:(x==1).sum()),losses=('corrected_if_L',lambda x:(x==-1).sum())).reset_index(),'change_summary.csv')
r=pd.DataFrame(out)
print(r.query('sample in ["unique","without_top2"] and model!="combined"')[['label','target','sample','model','n','pos','neg','auc']].round(3).to_string(index=False))

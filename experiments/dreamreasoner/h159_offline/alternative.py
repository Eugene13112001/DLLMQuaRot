from stats import *
d=get('retrieval.csv.gz')
m=np.load('memory.npz')
# Compare disagreement on the top neighbour to other possible tokens from the same past.
rows=[]
for key,g in d[d.available>0].groupby('key'):
 hist=m[key][:,4].astype(int)
 count=Counter();last={};j=0;freq=[]
 for a in g.itertuples():
  while j<a.available:
   token=hist[j];count[token]+=1;last[token]=j;j+=1
  assert j==a.available
  if len(count)<2:continue
  if not freq or freq[0]!=j:freq=[j,[x for x,c in count.most_common(2)],sorted(last,key=last.get,reverse=True)[:2]]
  frequent,recent=[x[1] if x[0]==a.token else x[0] for x in freq[1:]]
  rows.append((a.Index,frequent,recent))
q=pd.DataFrame(rows,columns=['idx','frequent','recent']).set_index('idx')
d=d.join(q,how='inner')
reports=[]
for l in [8,17,26,35]:
 u=d[d['matched'+str(l)]==0].copy()
 u['retrieved']=u['ref'+str(l)]
 u['joint']=u.at1==u.retrieved
 u['random']=np.where(u.early==1,u.future_count/(u.available-u['repeat']),0.)
 for mode,g in [('all',u),*u.groupby('mode')]:
  for kind,h in [('all',g),*g.groupby('kind')]:
   for cond,b in [('before',h),('changed_only',h[h.early==1]),('words_digits',h[h.type.isin(['word','digit'])]),('exact',h[h['same_step'+str(l)]==1])]:
    for k in ['random','frequent','recent']:
     y=b.joint.astype(float);r=b['random'] if k=='random' else (b.at1==b[k]).astype(float)
     diff=y-r;ids,uid=pd.factorize(b.uid)
     reports.append(dict(layer=l,mode=mode,kind=kind,subset=cond,ref=k,n=len(b),tasks=len(uid),changed=b.early.sum(),hits=y.sum(),rate=y.mean(),base=r.mean(),**contrast(ids,diff.mean(),(diff-diff.mean()).values/len(diff))))
save(adjust(pd.DataFrame(reports),['subset']),'alternative.csv')
save(q.reset_index(),'baselines.csv.gz')
print(get('alternative.csv').query('mode=="all" and layer==35 and subset=="before" and ref=="frequent"').to_string(index=False))

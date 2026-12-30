from stats import *
d=get('retrieval.csv.gz').join(get('baselines.csv.gz').set_index('idx'),how='inner')
out=[]
for l in [8,17,26,35]:
 s=d[d['matched'+str(l)]==0].copy()
 s['suggestion']=s['ref'+str(l)]
 s['sim']=s['near'+str(l)]
 s['band']=pd.cut(s.sim,[-2,.7,.8,.9,.95,2],labels=['<=.70','.70-.80','.80-.90','.90-.95','>.95'])
 for group,z in [('all',s),*s.groupby('kind'),*s.groupby('mode')]:
  for band,g in [('all',z),*z.groupby('band',observed=True)]:
   for label in ['at1','final']:
    y=g[label];a=(y==g.suggestion).astype(float);b=(y==g.frequent).astype(float)
    v=a-b;ids,u=pd.factorize(g.uid)
    out.append(dict(layer=l,group=group,band=band,label=label,n=len(y),tasks=len(u),matched=a.sum(),rate=a.mean(),base=b.mean(),changed=(y!=g.token).sum(),**contrast(ids,v.mean(),(v-v.mean()).values/len(v))))
save(adjust(pd.DataFrame(out),['label']),'similarity.csv')
print(get('similarity.csv').query('layer==35 and group=="all"').round(5).to_string(index=False))
z=get('pred_obs.csv.gz')
v=z[(z.route=='quant')&(z.kind!='Same')];rows=[]
for (label,kind),g in v.groupby(['label','kind']):
 for k in ['text','layer35','links']:
  a,h=auc(g.y,g[k]);r,t=auc(g.y,g.state)
  rows.append(dict(label=label,kind=kind,model=k,n=len(g),auc=a,ref=r,**contrast(pd.factorize(g.uid)[0],a-r,h-t)))
for label,g in v.groupby('label'):
 for k in ['text','layer35','links']:
  a,h=auc(g.y,g[k]);r,t=auc(g.y,g.state)
  rows.append(dict(label=label,kind='conflicts',model=k,n=len(g),auc=a,ref=r,**contrast(pd.factorize(g.uid)[0],a-r,h-t)))
save(adjust(pd.DataFrame(rows),['label']),'conflicts.csv')
print(get('conflicts.csv').query('kind=="conflicts"').round(5).to_string(index=False))

from measure import *
p=get('predictions.csv.gz')
d=get('pairs.csv.gz').set_index('id')
rows=[]
p=p[p.model=='combined']
for route,t in list(p.groupby('route'))+list(p[~p.route.eq('pooled')].groupby(p.route.str.split('_').str[0])):
 z=d.loc[t.id].copy()
 z['x']=t.Learly.to_numpy();z['y']=t.Rearly.to_numpy()
 for name,s in groups(z):
  y=s[['Learly','Rearly']].values.ravel()
  a,h=auc(y,s[['x','y']].values.ravel())
  b,v=auc(y,1-s[['ptL','ptR']].values.ravel())
  code,ids=pd.factorize(np.repeat(s.uid.values,2))
  test=contrast(code,a-b,h-v) if min(y.sum(),len(y)-y.sum())>=5 and len(ids)>=10 else {}
  rows.append(dict(route=route,group=name,n=len(s),tasks=len(ids),combined=a,confidence=b,**test))
x=adjust(pd.DataFrame(rows),['group'])
save(x,'vs_confidence.csv')
print(x[x.group=='all'].round(4).to_string(index=False))

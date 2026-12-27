from common import *
import common
R=common.R=read('events');u=col('uid',str);m=col('mode',str);tasks=np.unique(u)
s=[]
for f in [k for k in R[0] if k.startswith(('h8_','h17_','h26_','h35_'))]+['sep','top','gap','left','entropyB']:
 x=col(f)
 for mode in ['Q','K']:
  for y in ['changed','final_change','rate','flip']:
   z=col(y);v=[]
   for t in tasks:
    j=(m==mode)&(u==t);
    if not j.any():continue
    l,h=np.quantile(x[j],[.25,.75])
    if h>l:v.append([z[j&(x<=l)].mean(),z[j&(x>=h)].mean()])
   a,b=np.array(v).T;s.append(dict(feature=f,mode=mode,target=y,n=len(v),low=a.mean(),high=b.mean(),delta=(b-a).mean(),positive=(b>a).sum()))
save('quartiles',s)
for y in ['changed','final_change','rate','flip']:
 for r in sorted([q for q in s if q['target']==y and q['mode']=='Q' and q['feature'].startswith('h')],key=lambda q:-abs(q['delta']))[:3]:
  print(y,r['feature'],[(round(float(t['low']),3),round(float(t['high']),3),int(t['positive'])) for t in s if t['target']==y and t['feature']==r['feature']])


import csv
from pathlib import Path
def read(n):return list(csv.DictReader(open(n+'.csv')))
rows=[]
for name,old,fields in [('avg_scores','curves',['auc','train_auc','pure_auc','mixed_auc']),('avg_select','policies',['net','swaps','lost','mixed_fixed','pure_fixed'])]:
 def key(r):return (r['run'],r['source'],r['target'],r['group'],r.get('policy',''))
 base={(key(r),r['model']):r for r in read('../H72_local/'+old) if r['size'] in ['23','13','10'] and r['group']=='gate'}
 for r in read(name):
  if r['run']=='oof' or r['group']!='gate':continue
  for c in 'AB':
   b=base[key(r),c]
   for v in fields:
    rows.append([*key(r),c,r['model'],v,b[v],r[v],float(r[v])-float(b[v])])
with open('compare72.csv','w',newline='') as h:
 w=csv.writer(h);w.writerow(['run','source','target','group','policy','H72','H73','metric','old','new','delta']);w.writerows(rows)

import csv,numpy as np
def load(n):return list(csv.DictReader(open(n+'.csv')))
rows=[x for x in load('metrics') if x['group']=='gate']
fit=load('overfit')
for mode in ['Q','K']:
 for c in 'ABCDEF':
  z=[r for r in fit if r['run']=='h70' and r['source']==r['target']==mode and r['model']==c and r['fold']!='5']
  print(mode,c,*[round(np.nanmean([float(x[k]) for x in z]),3) for k in ['train_auc','test_auc','test_pure_auc','test_mixed_auc']])
for part in ['oof','val','code_to_math','math_to_code']:
 print(part)
 for t in 'QK':
  for s in [t,'both','K' if t=='Q' else 'Q']:
   rs=[r for r in rows if r['source']==s and r['target']==t and r['part']==part]
   print(s,t,'A',*[r['net'] for r in rs if r['model']=='A' and r['policy'] in ['p50','top1','top5','top10','top20']],'all top5',*[r['net'] for r in rs if r['policy']=='top5'],'all train5',*[r['net'] for r in rs if r['policy']=='train5'])
   if part=='oof':
    for r in rs:
     if r['policy']=='top5' and r['model']=='A':print('A top5',*[r[k] for k in ['pure_fixed','mixed_fixed','lost','macro','lo','hi']])
print('significant positives',sum(x['holm']!='' and float(x['holm'])<.05 and float(x['macro'])>0 and int(x['wins'])>int(x['losses']) for x in rows))

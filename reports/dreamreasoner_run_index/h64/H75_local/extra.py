from pathlib import Path
src=Path('verify.py').read_text().split("for stage in ['pre'")[0]
for name in ['features.npz','targets.npz','predictions.npz','models.npz','splits.csv','verification.csv']:
 src=src.replace(name,'suffix_'+name)
exec(src)
out=[]
for s in ('pre','first','local'):
 for t in 'QK':
  rr=[r for r in csv.DictReader(open('oof_h17.csv')) if r['stage']==s and r['mode']==t]
  score=np.array([float(r['score']) for r in rr]);y=np.array([int(r['net']) for r in rr])
  g=B['gates'][[int(r['bid']) for r in rr]]
  for frac in (.1,.3,.5,.75,.9):
   i=np.argsort(-score)[:round(len(y)*frac)]
   out.append(dict(stage=s,mode=t,fraction=frac,blocks=len(i),gates=sum(g[i]),total_checks=sum(g),net=sum(y[i]),total=sum(y),capture=sum(y[i])/sum(y)))
save('budget.csv',out)
out=[]
for t in 'QK':
 j=(B['kind']=='H35')&(B['mode']==t)&(B['gates']>0)
 for use in [0,1]:
  k=j.copy();k[j]=E['swap'][B['start'][j]]==use
  first=E['h17'][B['start'][k]].sum()
  net=(B['fixed']-B['lost'])[k].sum()
  out.append(dict(mode=t,first_swap=use,blocks=k.sum(),first_net=first,rest_net=net-first,total=net))
save('first_swap.csv',out)

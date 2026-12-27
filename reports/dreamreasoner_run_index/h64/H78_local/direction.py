from common import *
from scipy.stats import binomtest
pairs=read('pairs');out=[];rng=np.random.default_rng(7801)
for ds in ['H35','Rank']:
 for mode in 'QK':
  for lab in ['all','Same','Pure','Mixed']:
   rows=[z for z in pairs if z['kind']==ds and z['mode']==mode and z['effect']!='0' and (lab=='all' or lab=={'-1':'Same','1':'Pure','0':'Mixed'}[z['pure']])]
   if not rows:continue
   for f in ['delta','changed','final_change','next_pick','delay','rate']:
    a,b=np.array([[float(z[pre+'_'+f]) for pre in ('AB' if z['effect']=='-1' else 'BA')] for z in rows]).T
    diff=a-b;lo,hi=ci(diff);pos=(diff>0).sum();neg=(diff<0).sum()
    out.append(dict(kind=ds,mode=mode,group=lab,metric=f,n=len(a),bf_first=a.mean(),other_first=b.mean(),delta=diff.mean(),lo=lo,hi=hi,positive=pos,negative=neg,p=binomtest(pos,pos+neg).pvalue if pos+neg else 1))
save('bf_first',out)
for r in out:
 if r['kind']=='H35' and r['group']=='all':print(r['mode'],r['metric'],r['n'],*[round(r[x],3) for x in ('bf_first','other_first','p')])

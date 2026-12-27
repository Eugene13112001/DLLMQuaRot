from train import *
import train
R=train.R=read('main');s=np.load('predictions.npz')['impact_history_cv_both']
from collections import defaultdict
groups=defaultdict(list)
for i,r in enumerate(R):
 if r['kind']=='H35':groups[r['key'],r['block']].append(i)
out=[];stat=[]
for (key,b),v in groups.items():
 i=v[0]
 if not np.isfinite(s[i]):continue
 for name,w in [('full',v),('later',v[1:])]:
  for cat,h in [('all',None),('Pure','1'),('Mixed','0')]:
   net=sum(int(R[j]['effect']) for j in w if h==None or R[j]['swap_pure']==h)
   out.append(dict(key=key,block=b,mode=R[i]['mode'],scope=name,cat=cat,n=len(w),net=net,p=s[i]))
for t in 'QK':
 for name in ['full','later']:
  for cat in ['all','Pure','Mixed']:
   a=[r for r in out if r['mode']==t and r['scope']==name and r['cat']==cat]
   y=np.array([r['net'] for r in a]);x=np.array([r['p'] for r in a]);j=y!=0
   stat.append(dict(mode=t,scope=name,cat=cat,n=len(a),active=j.sum(),auc=auc(y[j]>0,x[j]),total=y.sum(),selected=(x>=.5).sum(),selected_net=y[x>=.5].sum()))
save('block_predictions',out);save('block_selection',stat)

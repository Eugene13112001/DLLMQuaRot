import torch,csv
a=list(csv.DictReader(open('events.csv')))
out=[]
for k in range(7201,7204):
 d=torch.load(f'runs/main_{k}_23_Q.pt',weights_only=True)
 for i,p in zip(d['test'].tolist(),d['models']['B']['test'][:,0].tolist()):
  r=a[i]
  if p>.6 and r['group']=='gate':
   out.append(dict(seed=k,event=i,p=p,mode=r['mode'],uid=r['uid'],label=r['label'],net=int(r['second'])-int(r['label']=='stable')))
with open('B60.csv','w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=out[0]);w.writeheader();w.writerows(out)
for m in 'QK':
 z=[r for r in out if r['mode']==m]
 print(m,len(set(r['event'] for r in z)),set((r['event'],r['uid'],r['label']) for r in z if r['net']==1))

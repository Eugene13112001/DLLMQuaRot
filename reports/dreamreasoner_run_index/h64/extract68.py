from verify68 import *
import numpy as np,gzip,math
from collections import Counter
with (O/'integrity.csv').open() as f:
 checks=list(csv.DictReader(f));assert len(checks)==156 and all(x['ok']=='True' for x in checks)
records=[];totals=[]
assert len(set(m['job']['uid'] for m in idx))==26
for m in idx:
 j=m['job'];mode='Q' if j['mode'].startswith('q') else 'K';d=H/j['key']
 res=read(d/'result.json');ix=0;cnt=Counter()
 assert m['layers']==[8,17,26,35] and m['width']==4096
 with (d/'hidden.bf16').open('rb') as f,gzip.open(d/'trace.jsonl.gz','rt',encoding='utf8') as g:
  for n,line in enumerate(g,1):
   x=json.loads(line);assert x['n']==n
   if x['h64_index'] is None:continue
   assert ix==x['h64_index'];ix+=1
   raw=f.read(1048576)
   u=np.frombuffer(raw,'<u2').reshape(4,32,4096)
   assert not ((u&32640)==32640).any()
   h=x['hidden'];q=x['q'];p=x['probs'];bp=x['bf_probs']
   order=sorted(range(len(h)),key=lambda i:(-bp[i],h[i] not in q,h[i]))
   assert sorted(h[i] for i in order[:len(q)])==x['bf_rank']
   flip=int(sorted(q)!=x['bf_rank'])
   if not x['gate']:
    cnt['extra']+=1;cnt['ef']+=flip;continue
   cnt['gate']+=1;cnt['flip']+=flip
   assert len(q)==1
   a=h.index(q[0]);b=max((i for i in range(len(h)) if i!=a),key=lambda i:(p[i],-h[i]));w=order[0]
   assert p[a]==max(p)
   same=int(all(x['tokens'][i]==x['bf_tokens'][i] for i in (a,w)))
   z=dict(mode=mode,uid=j['uid'],ds=j['ds'],split=j['split'],ix=ix-1,block=x['block'],step=x['step'],flip=flip,second=int(w==b),strict=flip*same,bftie=int(bp[w]==bp[order[1]]),gap=p[a]-p[b],tie=int(p[a]==p[b]),conf=p[a],nh=len(h),sep=abs(h[a]-h[b]),position=h[a],other=h[b],third=p[a]-sorted(p)[-3] if len(h)>2 else 1,logpos=math.log1p(x['block']),ntop=sum(r==max(p) for r in p),entropy=x['entropy'][a],entropy_delta=x['entropy'][a]-x['entropy'][b],margin=x['top2_probs'][a][0]-x['top2_probs'][a][1],margin_delta=x['top2_probs'][a][1]-x['top2_probs'][b][1])
   v=(u[:,[h[a],h[b]]].astype('<u4')<<16).view('<f4')
   norms=np.linalg.norm(v,axis=2);v=v/norms[:,:,None]
   for l,L in enumerate(m['layers']):
    c=v[l,0]@v[l,1];mx=abs(v[l]).max(1)
    z.update({f'cos{L}':c,f'norm{L}':norms[l,0],f'ratio{L}':np.log(norms[l,0]/norms[l,1]),f'max{L}':mx[0],f'dmax{L}':mx[0]-mx[1]})
    if l:
     prev=(v[l]*v[l-1]).sum(1)
     z.update({f'drift{L}':prev[0],f'ddiff{L}':prev[0]-prev[1]})
   records.append(z)
  assert n==m['passes'] and ix==m['checks'] and not f.read(1)
 totals.append(dict(mode=mode,uid=j['uid'],split=j['split'],length=res['length'],checks=ix,passes=n,**{k:cnt[k] for k in ['gate','flip','extra','ef']}))
 if len(totals)%10==0:print(len(totals),len(records))
for name,rows in [('gate',records),('tasks',totals)]:
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('OK',len(records))

import json,csv,hashlib,zipfile,gzip,io
import numpy as np
from pathlib import Path
p=Path.home()/'Downloads'
H=p/'dream_h64_pilot100_4x32_24576_v1'
def sha(f):
 with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
z=zipfile.ZipFile(p/'h35.zip')
assert sha(p/'h35.zip')=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
def rows(f):return list(csv.DictReader(open(f)))
def save(f,x):
 with open(f,'w',newline='') as g:
  w=csv.DictWriter(g,x[0]);w.writeheader();w.writerows(x)
hidden=rows('../H68_local/gate.csv')
hv={(x['uid'],x['mode'],int(x['ix'])):x for x in hidden}
assert len(hv)==9740
events=[];blocks=[];pre=[];extra=[];audit=[]
for kind in ['H35','H64']:
 root=Path('../H74_local')/kind
 old=rows(root/'blocks.csv');X=np.load(root/'features.npz')['pre'];fold=json.loads((root/'folds.json').read_text())
 jobs=json.loads(z.read('plan.json') if kind=='H35' else (H/'index.json').read_bytes())
 i=0
 for meta in jobs:
  if kind=='H35':
   j=meta;uid=j['ds']+str(j['id']);f=z.open(j['key']+'.jsonl.gz')
  else:
   j=meta['job'];uid=j['uid'];d=H/j['key']
   for file,digest in meta['sha'].items():assert sha(d/file)==digest
   f=open(d/'trace.jsonl.gz','rb')
  m='Q' if j['mode'].startswith('q') else 'K';last=None;start=len(events)
  with gzip.GzipFile(fileobj=f) as g:
   for n,line in enumerate(g,1):
    x=json.loads(line);b=x['block']
    if b!=last:
     last=b;o=old[i];assert (uid,m,b)==(o['uid'],o['mode'],int(o['block']))
     block=dict(kind=kind,uid=uid,ds=j['ds'],mode=m,block=b,fold=fold[uid],start=len(events),gates=int(o['gate']),fixed=int(o['fixed']),lost=int(o['lost']),flips=int(o['flip']))
     blocks.append(block);pre.append(X[i]);i+=1
    if not x['gate']:continue
    h=x['hidden'];a=x['q'][0];r=x['bf_rank'][0];q=x['probs'];c=max((pos for pos in h if pos!=a),key=lambda pos:(q[h.index(pos)],-pos))
    def pure(t):return int(all(x['tokens'][h.index(pos)]==x['bf_tokens'][h.index(pos)] for pos in (a,t)))
    w=sorted(q,reverse=True)
    e=dict(bid=len(blocks)-1,step=n,idx=len(events)-block['start']+1,conf=w[0],gap=w[0]-w[1],third=w[0]-w[2] if len(w)>2 else 1,left=len(h),sep=abs(a-c),near=sum(w[0]-v<=.02 for v in q),mean=np.mean(q),sd=np.std(q),a=a,c=c,ref=r,runner=int(r==c)-int(r==a),runner_pure=pure(c),flip=int(r!=a),flip_pure=int(r!=a)*pure(r))
    if kind=='H35':
     t=x['chosen'][0];l=x['local']
     e.update(h17=int(t==r)-int(a==r),h17_pure=pure(t) if t!=a else -1,swap=int(t!=a),margin=x['margin'],localdiff=int(l!=a),localgap=x['local_probs'][h.index(l)]-x['local_probs'][h.index(a)],localdist=abs(l-a))
     extra.append([0.]*31)
    else:
     v=hv.pop((uid,m,x['h64_index']));assert (int(v['block']),int(v['position']),int(v['other']))==(b,a,c)
     extra.append([float(v[k]) for k in list(v)[20:]])
     e.update(h17=0,h17_pure=-1,swap=0,margin=0,localdiff=0,localgap=0,localdist=0)
    events.append(e)
  f.close()
  audit.append(dict(kind=kind,key=j['key'],passes=n,checks=len(events)-start))
  if len(audit)%40==0:print(kind,len(audit),len(events))
 assert i==len(old)
assert not hv and len(events)==40878
for b in blocks:
 s=b['start'];v=events[s:s+b['gates']]
 assert sum(e['flip'] for e in v)==b['flips']
 assert sum(e['h17'] for e in v)==b['fixed']-b['lost']
print(len(extra[0]),len(extra[-1]))
save('audit.csv',audit);save('events.csv',events);save('blocks.csv',blocks)
np.savez_compressed('inputs.npz',pre=pre,hidden=extra)


import hashlib,csv,sys,json,gzip,os
from pathlib import Path
import numpy as np
from collections import Counter
O=Path(__file__).resolve().parent
H=Path.home()/'Downloads/dream_h64_pilot100_4x32_24576_v1'
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
idx=read(H/'index.json')
sig=sha(H/'protocol.json');pr=read(H/'protocol.json')
assert sig=='c07d1aadf80f4d314b865d89a5b78a33d8405ef2ed49c9c9c596f445b9adab26'
for k,name in [('plan','plan.json'),('script','collector.py'),('engine','engine64.py')]:assert sha(H/name)==pr[k]
assert len(idx)==52 and len(set(m['job']['key'] for m in idx))==52
assert all(c==2 for c in Counter(m['job']['uid'] for m in idx).values())
N=sum(m['checks'] for m in idx)
arr=np.lib.format.open_memmap(O.parent/'H70_local/candidates.npy',mode='r',dtype='<u2',shape=(N,4,2,4096))
rows=[];audit=[]
for m in idx:
 j=m['job'];mode='Q' if j['mode'].startswith('q') else 'K';d=H/j['key']
 assert read(d/'meta.json')==m and m['protocol']==sig and m['layers']==[8,17,26,35] and m['shape']==[m['checks'],4,32,4096]
 dig=hashlib.sha256();ix=0
 with (d/'hidden.bf16').open('rb') as f,gzip.open(d/'trace.jsonl.gz','rt',encoding='utf8') as g:
  for n,line in enumerate(g,1):
   x=json.loads(line);assert x['n']==n
   if x['h64_index'] is None:continue
   assert ix==x['h64_index'];ix+=1
   raw=f.read(1048576);dig.update(raw)
   v=np.frombuffer(raw,'<u2').reshape(4,32,4096)
   assert not ((v&32640)==32640).any()
   h=x['hidden'];q=x['q'];p=x['probs'];bp=x['bf_probs'];k=len(q)
   order=sorted(range(len(h)),key=lambda i:(-bp[i],h[i] not in q,h[i]))
   assert sorted(h[i] for i in order[:k])==x['bf_rank'] and k<len(h)
   picked=set(h.index(i) for i in q);ref=set(order[:k])
   a=min(picked,key=lambda i:(p[i],h[i]))
   b=max((i for i in range(len(h)) if i not in picked),key=lambda i:(p[i],-h[i]))
   same=lambda i:x['tokens'][i]==x['bf_tokens'][i]
   label='stable' if picked==ref else ('pure' if all(same(i) for i in picked^ref) else 'mixed')
   x1=x['top2_probs'];assert np.array_equal(arr[len(rows)],v[:,[h[a],h[b]]])
   rows.append(dict(mode=mode,uid=j['uid'],ds=j['ds'],split=j['split'],ix=ix-1,block=x['block'],step=x['step'],group='gate' if x['gate'] else 'extra',k=k,label=label,second=int((picked-{a})|{b}==ref),tie=int(bp[order[k-1]]==bp[order[k]]),tok_out=int(any(not same(i) for i in picked-ref)),tok_in=int(any(not same(i) for i in ref-picked)),gap=p[a]-p[b],conf=p[a],nh=len(h),sep=abs(h[a]-h[b]),position=h[a],other=h[b],third=min(1.,p[a]-sorted(p)[-3]) if len(h)>2 else 1,logpos=np.log1p(max(0,x['block'])),ntop=sum(r==max(p) for r in p),entropy=x['entropy'][a],entropy_delta=x['entropy'][a]-x['entropy'][b],margin=x1[a][0]-x1[a][1],margin_b=x1[b][0]-x1[b][1],qtie=int(p[a]==p[b])))
  assert n==m['passes'] and ix==m['checks'] and not f.read(1)
 for name in ['hidden.bf16','trace.jsonl.gz','result.json']:
  actual=dig.hexdigest() if name=='hidden.bf16' else sha(d/name)
  assert actual==m['sha'][name]
  audit.append(dict(key=j['key'],file=name,sha256=actual,verified=1))
 if len(audit)%30==0:print(len(audit)//3,len(rows))
arr.flush()
assert len(rows)==N
for name,data in [('rechecked',rows),('integrity',audit)]:
 with (O/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
print(Counter((z['mode'],z['group'],z['label']) for z in rows))

assert sha(O/'events.csv')==sha(O/'rechecked.csv');print('ALL VERIFIED',sha(O.parent/'H70_local/candidates.npy'))

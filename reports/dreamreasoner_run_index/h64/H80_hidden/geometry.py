from common import *
from extract import *
import orjson
events={(r['key'],int(r['n'])):r for r in csv.DictReader(open('../H78_local/events.csv')) if r['kind']=='H64'}
out=[];hashes=[]
for z in json.loads((H/'index.json').read_bytes()):
 k=z['job']['key'];d=H/k;hh=hashlib.sha256();i=0
 blob=(d/'trace.jsonl.gz').read_bytes();assert sha(blob)==z['sha']['trace.jsonl.gz']
 with open(d/'hidden.bf16','rb') as f:
  for line in gzip.decompress(blob).splitlines():
   x=orjson.loads(line)
   if x['h64_index'] is None:continue
   assert i==x['h64_index'];i+=1
   raw=f.read(1048576);hh.update(raw)
   if not x['gate']:continue
   r=events.pop((k,x['n']));a,b=int(r['a']),int(r['c'])
   assert x['chosen']==[a] and b==int(r['survivor']) and int(r['final_change'])>=0
   h=x['hidden'];ai,bi=h.index(a),h.index(b)
   for name,j in [('A',ai),('B',bi)]:
    r['entropy'+name]=x['entropy'][j];r['margin'+name]=x['top2_probs'][j][0]-x['top2_probs'][j][1]
   ids=[a,b]+[j for j in h if j not in (a,b)]
   v=(np.frombuffer(raw,'<u2').reshape(4,32,4096)[:,ids].astype('<u4')<<16).view('<f4')
   norms=np.linalg.norm(v,axis=2);v/=norms[:,:,None]
   for l,L in enumerate(z['layers']):
    t=v[l];cos=t[:2]@t.T
    row=dict(cos=cos[0,1],normA=norms[l,0],normB=norms[l,1],peakA=abs(t[0]).max(),peakB=abs(t[1]).max())
    for j,c in enumerate('AB'):
     row['mean'+c]=cos[j,2:].mean() if len(ids)>2 else 0
     row['max'+c]=cos[j,2:].max() if len(ids)>2 else 0
     if l:row['drift'+c]=1-t[j]@v[l-1,j]
    r.update({'h%d_'%L+key:val for key,val in row.items()})
   out.append(r)
  assert i==z['checks'] and not f.read(1) and hh.hexdigest()==z['sha']['hidden.bf16']
 hashes.append(dict(key=k,trace=sha(blob),hidden=hh.hexdigest(),checks=i))
 if len(hashes)%5==0:print(len(hashes),len(out))
assert not events and len(out)==9740
save('events',out);save('hashes',hashes)

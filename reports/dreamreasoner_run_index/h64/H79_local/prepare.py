from common import *
from extract import *
import orjson,math
src=Path('../H78_local')
for line in (src/'SHA256.txt').read_text().splitlines():
 h,n=line.split()
 if n in ('events.csv','pairs.csv','names.json','folds.json','traces.csv'):assert sha((src/n).read_bytes())==h
T=read('../H78_local/traces');idx={(x['kind'],x['uid'],x['mode']):x for x in T}
pairs=[r for r in read('../H78_local/pairs') if r['kind']=='H35']
assert len(pairs)==160
wanted={(r['uid'],r['mode'],r['n']) for r in pairs}
E={}
for r in csv.DictReader(open(src/'events.csv')):
 if r['kind'] in ['Native','OmniNative','H35'] and (r['uid'],r['mode'],r['n']) in wanted:E[r['uid'],r['mode'],r['n'],r['kind']]=r
z=zipfile.ZipFile(p/'h35.zip')
def decode(l):
 x=orjson.loads(l)
 if type(x)==list:return tuple(x[i] for i in [0,1,2,4,5,6,7])
 return tuple(x[i] for i in ['block','step','q','chosen','hidden','tokens','probs'])
def follow(f,b,pos,tok):
 changes=0
 for delay in range(1,33):
  bb,_,_,cc,h,t,pr=decode(f.readline());assert bb==b and pos in h
  cur=t[h.index(pos)]
  if delay==1:nxt=cur;post=dict(zip(h,t))
  if pos in cc:return nxt,cur,delay,post
 raise ValueError()
features=json.load(open('names.json'))['history']
rows=[];X=[]
for row in pairs:
 uid,m,n,ds=[row[x] for x in ('uid','mode','n','ds')];kind='Native' if ds=='aime' else 'OmniNative'
 left,right=[idx[k,uid,m] for k in (kind,'H35')]
 u,v=[E[uid,m,n,k] for k in (kind,'H35')]
 assert u['action']=='A' and v['action']=='B'
 A=int(u['a']);B=int(u['c'])
 f=(next(p.glob('dream_aime90*')) if kind=='Native' else Path('../../h28/rawtest'))/(left['key']+'.jsonl.gz')
 data=[f.read_bytes(),z.read(right['key']+'.jsonl.gz')]
 assert [sha(d) for d in data]==[left['sha'],right['sha']]
 with gzip.GzipFile(fileobj=io.BytesIO(data[0])) as a,gzip.GzipFile(fileobj=io.BytesIO(data[1])) as b:
  for i in range(1,int(n)+1):
   l,r=a.readline(),b.readline();x,y=decode(l),decode(r)
   if i<int(n):assert x==y
   else:assert x[:3]==y[:3] and x[4:]==y[4:] and x[3]==[A] and y[3]==[B]
  rec=orjson.loads(r);h,t,pr=x[4:];tt=dict(zip(h,t));bf=dict(zip(h,rec['bf_tokens']))
  assert rec['bf_rank']==[int(row['teacher'])]
  pairtype='Pure' if all(bf[q]==tt[q] for q in (A,B)) else 'Mixed'
  z1,z2=follow(a,x[0],B,tt[B]),follow(b,x[0],A,tt[A])
  for key,post,pos in [('A',z1,B),('B',z2,A)]:
   assert [int(float(row[key+'_'+s])) for s in ['changed','final_change','delay']]==[int(post[0]!=tt[pos]),int(post[1]!=tt[pos]),post[2]]
  shared=set(z1[3])&set(z2[3]);diff=sum(z1[3][q]!=z2[3][q] for q in shared)
  rows.append(dict(**row,key=right['key'],base=left['key'],A=A,B=B,left=len(h),type78={'1':'Pure','0':'Mixed','-1':'Same'}[row['pure']],pairtype=pairtype,shared=len(shared),diff=diff,tokenA=tt[A],tokenB=tt[B],A_if_wait=z2[1],B_if_wait=z1[1],prefix_verified=1))
  assert all(u[f]==v[f] for f in features[1:])
  X.append([math.log1p(int(row['block']))]+[float(u[f]) for f in features[1:]])
save('pairs',rows);np.save('X.npy',np.array(X))
print(len(rows),Counter((r['mode'],r['type78'],r['pairtype']) for r in rows))


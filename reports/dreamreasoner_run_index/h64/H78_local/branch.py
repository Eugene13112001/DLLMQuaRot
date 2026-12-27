from common import *
from extract import *
import orjson
T=read('traces');idx={(x['kind'],x['uid'],x['mode']):x for x in T}
obs={}
with open('events.csv') as f:
 for r in csv.DictReader(f):
  if r['kind'] in ('H35','Native','OmniNative','Rank'):obs[r['key'],int(r['n'])]=r
def decode(l):
 x=orjson.loads(l)
 if type(x)==list:return tuple(x[i] for i in [0,1,2,4,5,6,7])
 return tuple(x[i] for i in ['block','step','q','chosen','hidden','tokens','probs'])
Z=zipfile.ZipFile(p/'h35.zip')
def lines(r):
 f=r['kind'];s=r['key']+'.jsonl.gz'
 if f=='H35':return gzip.GzipFile(fileobj=Z.open(s))
 return gzip.open((next(p.glob('dream_aime90*')) if f!='OmniNative' else Path('../../h28/rawtest'))/s)
audit=[];pairs=[]
for t in T:
 if t['kind'] not in ['H35','Rank']:continue
 ref=idx.get(('Native' if t['ds']=='aime' else 'OmniNative',t['uid'],t['mode']))
 if not ref:continue
 status='end';same=True
 with lines(t) as x, lines(ref) as y:
  for i,(l,r) in enumerate(zip(x,y),1):
   a=decode(l);b=decode(r)
   if a[:3]!=b[:3] or a[4:]!=b[4:]:status='state_diff';break
   if a[3]==b[3]:continue
   v=obs.get((t['key'],i));w=obs.get((ref['key'],i))
   if not v or not w:status='outside_gate';break
   if v['action']!='B':status='third';break
   assert w['action']=='A' and v['a']==w['a'] and v['c']==w['c']
   status='pair'
   z=dict(kind=t['kind'],uid=t['uid'],mode=t['mode'],ds=t['ds'],n=i,block=v['block'],pure=v['pure'],effect=v['effect'],control=t['control'],h17=t['h17'],teacher=v['teacher'])
   for f in ['delta','changed','delay','next_pick','final_change','rate','rank']:
    z['A_'+f]=float(w[f]);z['B_'+f]=float(v[f])
   pairs.append(z);break
 audit.append(dict(key=t['key'],native=ref['key'],step=i,status=status))
save('pair_audit',audit);print(Counter((a['key'].endswith('bf_rank'),a['status']) for a in audit))
if pairs:
 save('pairs',pairs);res=[]
 for ds in ['H35','Rank']:
  for t in 'QK':
   for col in ['all','Same','Pure','Mixed','fixed','spoiled']:
    rr=[z for z in pairs if z['kind']==ds and z['mode']==t and (col=='all' or col=={'-1':'Same','0':'Mixed','1':'Pure'}[z['pure']] or (ds=='H35' and int(z['h17'])-int(z['control'])=={'fixed':1,'spoiled':-1}.get(col,9)))]
    for f in ['delta','changed','delay','next_pick','final_change','rate','rank']:
     a=np.array([[z['A_'+f],z['B_'+f]] for z in rr if f!='rank' or min(z['A_rank'],z['B_rank'])>=0])
     if not len(a):continue
     d=a[:,1]-a[:,0];lo,hi=ci(d)
     res.append(dict(kind=ds,mode=t,group=col,metric=f,n=len(a),afterA=a[:,0].mean(),afterB=a[:,1].mean(),diff=d.mean(),lo=lo,hi=hi))
 save('paired_branches',res)

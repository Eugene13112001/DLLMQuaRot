import csv,json,hashlib,zipfile,io,os
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.stats import spearmanr
def sha(f):
 with open(f,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def save(f,r):
 with open(f+'.csv','w',newline='') as g:
  w=csv.DictWriter(g,r[0]);w.writeheader();w.writerows(r)
def read(f):return list(csv.DictReader(open(f)))
names=['H17','A','B','C','D','E','F']
bands=['0-4K','4-8K','8-16K','16-24K']
def band(b):return bands[int(b>=4096)+int(b>=8192)+int(b>=16384)]
def prep():
 root=Path('../H75_local');archive=Path.home()/'Downloads/h35.zip'
 assert sha(archive)=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 for line in (root/'SHA256.txt').read_text().splitlines():
  h,n=line.split()
  if n in ['blocks.csv','events.csv','audit.csv']:assert sha(root/n)==h
 z=zipfile.ZipFile(archive);plan=json.loads(z.read('plan.json'));ref={r['key']:r for r in csv.DictReader(io.StringIO(z.read('per_id.csv').decode('utf-8-sig')))}
 B=read(root/'blocks.csv');E=read(root/'events.csv');i=0;events=[];traces=[]
 f='../H74_local/H35/blocks.csv'
 assert sha(f)=='85bcfb57850aedec494066591d725369c08fc183555606258c64ce47ef53cdbb'
 for b,r in zip(B,read(f)):
  assert all(b[k]==r[k] for k in ('uid','mode','block','fixed','lost'))
  b['steps']=r['steps']
 for j in plan:
  key=j['key'];mode='Q' if 'qumix' in key else 'K';ds=j['ds'];uid=ds+str(j['id']);start=len(events);n=0
  b0=i
  while i<len(B) and (B[i]['kind'],B[i]['uid'],B[i]['mode'])==('H35',uid,mode):
   b=B[i];s=int(b['start']);block=int(b['block'])
   for k,e in enumerate(E[s:s+int(b['gates'])],1):
    assert int(e['bid'])==i and int(e['idx'])==k and int(e['step'])>n
    step=int(e['step'])-n;left=int(e['left']);speed=(32-left)/max(1,step-1)
    assert block>=32 and float(e['conf'])<=.6 and float(e['gap'])<=.02
    assert int(e['swap'])==int(int(e['localdiff']) and float(e['margin'])>=.01)
    events.append(dict(key=key,block=block,band=band(block),within=step,speed=speed,**e))
   n+=int(b['steps']);i+=1
  t=events[start:]
  assert n==j['passes'] and len(t)==j['checks'] and sum(int(e['swap']) for e in t)==j['swaps']
  for c,v in [('gate_fixed','1'),('gate_spoiled','-1')]:assert sum(e['h17']==v for e in t)==int(ref[key][c])
  traces.append(dict(key=key,uid=uid,ds=ds,mode=mode,length=j['length'],terminal=j['terminal'],passes=n,blocks=i-b0,start=start,checks=len(t),swaps=j['swaps'],source_trace=j['source_trace']))
 assert len(traces)==226 and len(events)==31138 and sum(j['passes'] for j in traces)==756531
 save('checks',events);save('traces',traces)
if not Path('checks.csv').exists():prep()
T=read('traces.csv');E=read('checks.csv')
def col(a,k,dtype=int):return np.array([x[k] for x in a],dtype=dtype)
tid=np.repeat(np.arange(len(T)),col(T,'checks'));assert np.array_equal(col(T,'key',str)[tid],col(E,'key',str))
swap=col(E,'swap').astype(bool);pure=col(E,'h17_pure');y=col(E,'h17');idx=col(E,'idx');speed=col(E,'speed',float);conf=col(E,'conf',float);margin=col(E,'margin',float)
assert (swap==(pure>=0)).all() and (swap[~(y==0)]).all()
assert swap.sum()==7008
net=[];replay=[];dec=[];actions={}
for name in names:
 run=np.ones(len(E),bool);keep=np.zeros(len(E),bool)
 for i in range(len(E)):
  if idx[i]==1:count=0;first=None
  if name=='A':run[i]=idx[i]==1
  elif name in ['B','C','D']:run[i]=count<{'B':1,'C':2,'D':3}[name]
  elif name=='F' and count:run[i]=conf[i]<=conf[first] and speed[i]<=speed[first]
  keep[i]=run[i] and swap[i] and (name!='E' or not count or margin[i]>=.015)
  if keep[i]:
   if not count:first=i
   count+=1
 actions[name]=(run,keep)
 assert np.all(~keep|swap)
 for k,t in enumerate(T):
  a=int(t['start']);end=a+int(t['checks']);s=slice(a,end);diff=np.flatnonzero(swap[s]!=keep[s]);d=a+diff[0] if len(diff) else None
  replay.append(dict(**t,policy=name,reuse=int(d is None),replay=int(d is not None),first_diff_pass=E[d]['step'] if d is not None else '',first_diff_block=E[d]['block'] if d is not None else '',first_diff_index=idx[d] if d is not None else '',same_prefix_passes=int(E[d]['step'])-1 if d is not None else int(t['passes']),run=int(run[s].sum()),kept=int(keep[s].sum()),net=int(y[s]@keep[s]),original_net=int(y[s].sum())))
  if d is None:assert np.array_equal(keep[s],swap[s])
for i,e in enumerate(E):
 r=dict(key=e['key'],step=e['step'],block=e['block'],idx=e['idx'])
 for name,(run,keep) in actions.items():r[name+'_check']=int(run[i]);r[name+'_swap']=int(keep[i])
 dec.append(r)
save('decisions',dec);save('reuse',replay);save('replay_plan',[r for r in replay if r['replay']])
assert all(np.all(~actions[x][1]|actions[z][1]) for x,z in [('A','B'),('B','C'),('C','D'),('B','F'),('B','E')])
M=col(T,'mode',str);DS=col(T,'ds',str);L=col(T,'length');term=col(T,'terminal');P=col(E,'block');S=col(E,'band',str)
def counts(v):return np.bincount(tid,weights=v,minlength=len(T)).astype(int)
rng=np.random.default_rng(76001);stats=[];ss=[]
for mode in ['Q','K','both']:
 team=(M==mode)|(mode=='both')
 for dim,labels,vals in [('all',['all'],None),('dataset',['aime','omni'],DS),('length',bands,np.array([band(k-1) for k in L])),('position',bands,S),('terminal',[0,1],term)]:
  for val in labels:
   sub=team.copy()
   if dim not in ('all','position'):sub&=vals==val
   j=sub[tid]
   if dim=='position':j&=S==val;sub&=counts(j)>0
   for name,(run,keep) in actions.items():
    re=sum(int(r['reuse']) for r,ok in zip(replay[names.index(name)*226:][:226],sub) if ok)
    for cat,part in [('all',swap),('Pure',pure==1),('Mixed',pure==0)]:
     use=j&part;w=use&keep;z=counts(y*w);base=counts(y*use);v=z.sum();orig=base.sum()
     row=dict(mode=mode,dim=dim,group=val,policy=name,category=cat,traces=int(sub.sum()),checks=int(j.sum()) if cat=='all' else '',run=int((j&run).sum()) if cat=='all' else '',saved=int((j&~run).sum()) if cat=='all' else '',swaps=int(w.sum()),fixed=int((w&(y>0)).sum()),spoiled=int((w&(y<0)).sum()),other=int((w&(y==0)).sum()),net=v,base=orig,delta=v-orig,retained=v/orig if orig else '',reuse=re if dim!='position' and cat=='all' else '',replay=int(sub.sum())-re if dim!='position' and cat=='all' else '')
     stats.append(row)
     if mode!='both' and dim=='all':
      diff=(z-base)[sub];lo,hi=np.percentile(rng.choice(diff,(5000,len(diff))).sum(1),[2.5,97.5])
      ss.append(dict(**row,lo=lo,hi=hi))
save('groups',stats);save('summary',ss)
for r in ss:
 if r['category']=='all':print(*[r[k] for k in ['mode','policy','run','swaps','fixed','spoiled','net','delta','lo','hi','reuse','replay']])
print('all baseline',len(E),sum(y))

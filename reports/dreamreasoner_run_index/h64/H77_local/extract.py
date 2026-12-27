import csv,json,hashlib,zipfile,io,gzip,sys,math,statistics
from pathlib import Path
from collections import Counter
p=Path.home()/'Downloads';H=next(p.glob('dream_h64_pilot*'))
def sha(b):return hashlib.sha256(b).hexdigest()
def save(f,r):
 with open(f+'.csv','w',newline='') as g:
  w=csv.DictWriter(g,r[0]);w.writeheader();w.writerows(r)
def jobs():
 z=zipfile.ZipFile(p/'h35.zip')
 assert sha((p/'h35.zip').read_bytes())=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 for j in json.loads(z.read('plan.json')):
  k=j['key'];blob=z.read(k+'.jsonl.gz');assert sha(blob)==json.loads(z.read(k+'.json'))['trace_sha']
  yield 'H35',k,j['ds']+str(j['id']),j['ds'],blob,j
 for r in json.loads((H/'index.json').read_bytes()):
  j=r['job'];k=j['key'];d=H/k;blob=(d/'trace.jsonl.gz').read_bytes();assert sha(blob)==r['sha']['trace.jsonl.gz']
  yield 'H64',k,j['uid'],j['ds'],blob,dict(length=json.loads((d/'result.json').read_bytes())['length'],passes=r['passes'])
 for root in sorted(p.glob('dream_aime*')):
  for f in sorted(root.glob('*.jsonl.gz')):
   k=f.name.split('.')[0];j=f.with_name(k+'.json')
   v=json.loads(j.read_bytes()) if j.exists() else {}
   yield ('BF16' if 'bf16' in k else 'Rank' if 'bf_rank' in k else 'Native'),k,'aime'+k.split('_')[0],'aime',f.read_bytes(),dict(length=v.get('length',len(v.get('token_ids',[]))))
 for f in sorted(Path('../../h28/rawtest').glob('*.jsonl.gz')):
  if 'h17' not in f.name:yield 'OmniNative',f.name.split('.')[0],'omni'+f.name.split('_')[0],'omni',f.read_bytes(),{}
 z=zipfile.ZipFile(next(p.glob('DreamReasoner_H01*/DreamReasoner_data.zip')))
 a=zipfile.ZipFile(io.BytesIO(z.read('Downloads/h31.zip')))
 for n in a.namelist():
  if n.endswith('jsonl.gz'):
   ds,id=n.split('/')[-1].split('_')[:2];yield 'H31',n.split('.')[0],ds+id,ds,a.read(n),{}
def extract(kind,k,uid,ds,blob,j):
 m='Q' if 'qumix' in k else 'K' if 'dllm' in k else 'BF'
 rr=[];hist=[];last=None;missing=0;single=0;trans=0;total=0;num=0;conf=0;changes=0
 for n,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
  x=json.loads(line)
  if type(x)==list:
   b,s,q,_,ch,h,t,v,bt,_=x;ref=ch if bt else None
  else:
   b,s,q,ch,h,t,v=[x[a] for a in ('block','step','q','chosen','hidden','tokens','probs')]
   bt=x.get('bf_tokens');ref=x.get('bf_rank')
  assert len(h)==len(v)==len(t) and set(ch)<=set(h)
  total+=len(ch)
  if last is not None and b==last and s==prevstep+1 and set(h)==set(ph)-set(pc):
   trans+=1
   inds=[ph.index(a) for a in h];op=[pv[i] for i in inds];ot=[pt[i] for i in inds]
   nt=sum(a!=c for a,c in zip(ot,t));ma=sum(abs(a-c) for a,c in zip(op,v))/len(h)
   if len(pc)==1:single+=1;num+=len(h);changes+=nt;conf+=ma
   if pending:
    d=rr[-1];N=len(h);pn=inv=0
    for a in range(N):
     for c in range(a):
      if op[a]!=op[c] and v[a]!=v[c]:
       pn+=1;inv+=(op[a]-op[c])*(v[a]-v[c])<0
    d.update(valid=1,remaining=N,change=nt,rate=nt/N,mae=ma,inv=inv,pairs=pn,rank=inv/pn if pn else -1,top_change=int(h[max(range(N),key=lambda a:(op[a],-h[a]))]!=h[max(range(N),key=lambda a:(v[a],-h[a]))]))
   hist.append((ph,pt,pv,nt/len(h),ma));hist=hist[-4:]
  else:
   if last is not None and b==last:missing+=1
   hist=[]
  pending=b>=32 and len(q)==1 and len(h)>1 and max(v)<=.6 and max(v)-sorted(v)[-2]<=.02
  if kind in ('H35','H64'):assert pending==x['gate']
  if pending:
   a=q[0];c=max((i for i in h if i!=a),key=lambda i:(v[h.index(i)],-i))
   def pure(l):return int(all(t[h.index(i)]==bt[h.index(i)] for i in (a,l)))
   flip=typ=eff=styp=runner=-1
   if ref:
    r=ref[0];flip=int(r!=a);typ=pure(r) if flip else -1;runner=int(r==c)-int(r==a)
    eff=int(ch==ref)-int(q==ref);styp=pure(ch[0]) if ch!=q else -1
   w=sorted(v,reverse=True)
   d=dict(kind=kind,key=k,uid=uid,ds=ds,mode=m,n=n,block=b,step=s,left=len(h),top=w[0],gap=w[0]-w[1],third=w[0]-w[2] if len(w)>2 else 1,sep=abs(a-c),near=sum(w[0]-l<=.02 for l in v),mean=sum(v)/len(v),a=a,c=c,hist=len(hist),swap=int(ch!=q),flip=flip,pure=typ,effect=eff if ref else -9,swap_pure=styp,runner=runner if ref else -9,valid=0,remaining=0,change=0,rate=-1,mae=-1,inv=0,pairs=0,rank=-1,top_change=-1)
   for lag in range(1,5):
    u=[0]*9
    if len(hist)>=lag:
     hh,tt,pp,rate,ma=hist[-lag];ii=hh.index(a);jj=hh.index(c)
     u=[rate,ma,v[h.index(a)]-pp[ii],v[h.index(c)]-pp[jj],int(t[h.index(a)]!=tt[ii]),int(t[h.index(c)]!=tt[jj]),sum(l>pp[ii] for l in pp)/len(hh),sum(l>pp[jj] for l in pp)/len(hh),pp[ii]-pp[jj]]
    for name,val in zip('rate mae da dc ta tc ra rc gap'.split(),u):d['lag'+str(lag)+'_'+name]=val
   rr.append(d)
  ph,pt,pv,pc,last,prevstep=h,t,v,ch,b,s
 if 'passes' in j:assert j['passes']==n
 if kind=='H35':assert len(rr)==j['checks']
 return rr,dict(kind=kind,key=k,uid=uid,ds=ds,mode=m,sha=sha(blob),passes=n,length=j.get('length') or total,gate=len(rr),valid=sum(d['valid'] for d in rr),transitions=trans,breaks=missing,single=single,tot_remaining=num,tot_change=changes,sum_mae=conf,control=j.get('control',-1),h17=j.get('h17',-1),terminal=j.get('terminal',-1))
if __name__=='__main__':
 R=[];T=[];err=[]
 for kind,k,uid,ds,blob,j in jobs():
  if len(T)%50==0:print(len(T),kind,k,len(R),flush=True)
  try:r,t=extract(kind,k,uid,ds,blob,j)
  except Exception as e:
   if kind in ('H35','H64'):raise
   err.append(dict(kind=kind,key=k,error=repr(e)));continue
  R.extend(r);T.append(t)
  if len(T)==278:save('main',R);save('main_traces',T)
 save('events',R);save('traces',T)
 if err:save('issues',err)
 print(Counter(x['kind'] for x in T),Counter(x['kind'] for x in R),len(err))

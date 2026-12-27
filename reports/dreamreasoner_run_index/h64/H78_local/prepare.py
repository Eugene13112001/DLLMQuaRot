from extract import *
import orjson
src=Path('../H77_local')
for l in (src/'SHA256.txt').read_text().splitlines():
 h,n=l.split()
 if n in ['inventory.csv','events.csv','traces.csv','names.json','folds.json']:assert sha((src/n).read_bytes())==h
inv=list(csv.DictReader(open('inventory.csv')));T=list(csv.DictReader(open(src/'traces.csv')))
it=csv.DictReader(open(src/'events.csv'));meta=[];out=open('events.csv','w',newline='');side=open('third.csv','w',newline='');w=ww=None
def unpack(l):
 x=orjson.loads(l)
 if isinstance(x,list):return x[0],x[1],x[2],x[4],x[5],x[6],x[7],x[4] if x[8] else None
 return tuple(x[f] for f in ['block','step','q','chosen','hidden','tokens','probs'])+(x.get('bf_rank'),)
for ti,(kind,k,uid,ds,blob,j) in enumerate(jobs()):
 t=T[ti];assert (kind,k,sha(blob))==(t['kind'],t['key'],t['sha']) and k==inv[ti]['key']
 ev=[next(it) for _ in range(int(t['gate']))]
 if inv[ti]['status']!='ok':continue
 lines=gzip.decompress(blob).splitlines();assert len(lines)==int(t['passes'])
 cache={}
 def get(i):
  if i not in cache:cache[i]=unpack(lines[i])
  return cache[i]
 def follow(pos):
  tok=tt[h.index(pos)];p0=pp[h.index(pos)];final=-1;delay=-1;changes=0;last=tok
  for d in range(1,33):
   if i+d>=len(lines):break
   bb,ss,_,cc,hh,ts,ps,_=get(i+d)
   if bb!=b:break
   assert ss==s+d and pos in hh
   jj=hh.index(pos);cur=ts[jj];changes+=int(cur!=last);last=cur
   if d==1:
    assert set(hh)==set(h)-set(ch)
    p1=ps[jj];nxt=cur;rank=1+sum(v>p1 for v in ps)
   if pos in cc:final=cur;delay=d;break
  return dict(survivor=pos,p0=p0,p1=p1,delta=p1-p0,token0=tok,token1=nxt,changed=int(tok!=nxt),delay=delay,next_pick=int(delay==1),next_rank=rank,final=final,final_change=int(final!=tok) if delay>0 else -1,changes=changes)
 counts=Counter()
 for row in ev:
  i=int(row['n'])-1;b,s,q,ch,h,tt,pp,ref=get(i);a=int(row['a']);c=int(row['c'])
  assert b==int(row['block']) and s==int(row['step']) and row['key']==k and q==[a] and len(ch)==1
  assert c==max((pos for pos in h if pos!=a),key=lambda pos:(pp[h.index(pos)],-pos))
  if ref:assert int(ref!=q)==int(row['flip'])
  act='A' if ch==[a] else 'B' if ch==[c] else 'third';counts[act]+=1
  r=dict(**row,tid=ti,chosen=ch[0],action=act,teacher=ref[0] if ref else -1)
  if act=='third':
   for pos in (a,c):
    v=dict(**r,**follow(pos))
    if ww is None:ww=csv.DictWriter(side,v);ww.writeheader()
    ww.writerow(v)
   v=dict(**r,**{z:-1 for z in follow(a)})
  else:
   v=dict(**r,**follow(c if act=='A' else a));counts['censored']+=int(v['delay']<0)
  if w is None:w=csv.DictWriter(out,v);w.writeheader()
  w.writerow(v)
 meta.append(dict(tid=ti,**t,A=counts['A'],B=counts['B'],third=counts['third'],censored=counts['censored']))
 if len(meta)%100==0 or len(meta)==278:
  out.flush();side.flush();save('traces',meta);print(len(meta),kind,sum(t['third'] for t in meta),flush=True)
assert next(it,None)==None and len(meta)==768
out.close();side.close();save('traces',meta);print('Done',sum(int(r['gate']) for r in meta),sum(r['censored'] for r in meta))

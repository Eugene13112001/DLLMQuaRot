import gzip,orjson as js,hashlib
import pandas as pd
from pathlib import Path
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
T=Tokenizer.from_file(str(D.parents[2]/'out/aime90_loop_audit_98d1hpob/tokenizer.json'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dec(ids):return T.decode(ids,skip_special_tokens=False)
def word(z):return dec([z])
def scan(f,a,limit):
 rows={};sw=0;n=0;bad=0
 with gzip.open(f) as stream:
  for line in stream:
   row=js.loads(line)
   b,t,q,bf,ch,h,z,p,u,v=row
   n+=1
   sw+=set(ch)!=set(q)
   if b>limit:continue
   if t==1:seen={}
   assert len(ch)==len(q)
   rows[b,t]=(row,seen.copy())
   for j in ch:
    seen[j]=z[h.index(j)]
    if 0<=b+j<len(a):assert a[b+j]==seen[j]
 return rows,n,sw
pairs=[];ev=[];nb=[]
for r in pd.read_csv(D.parent/'h6_aligned_20261213/pairs.csv').itertuples():
 fs=[Path(r.q_path),Path(r.r_path)]
 assert [sha(f) for f in fs]==[r.q_sha,r.r_sha]
 x,y=[js.loads(f.read_bytes()) for f in fs]
 a,c=x['token_ids'],y['token_ids']
 j=next((k for k,(i,l) in enumerate(zip(a,c)) if i!=l),min(len(a),len(c)))
 tf,rf=[f.with_suffix('.jsonl.gz') for f in fs]
 assert sha(rf)==r.trace_sha
 A,n,_=scan(tf,a,j);B,m,sw=scan(rf,c,j)
 key=dict(id=r.id,method=r.method,sample=r.sample,effect=r.effect)
 count=eq=bad=0;used=set()
 for (b,t),(row,vis) in B.items():
  if (b,t) not in A:continue
  ar,av=A[b,t]
  if vis!=av or row[5]!=ar[5]:continue
  if any(row[k]!=ar[k] for k in [2,6,7]):bad+=1;continue
  _,_,q,bf,ch,h,z,p,u,v=row
  if set(q)==set(ch):
   eq+=1;continue
  count+=1
  L=set(q)-set(ch);R=set(ch)-set(q);S=L|R
  rem=sorted(set(h)-set(q)-set(ch))
  def state(i):return (b+i,word(z[h.index(i)]),word(u[h.index(i)]),p[h.index(i)],v[h.index(i)])
  def fmt(arr):return str([state(i) for i in sorted(arr)])
  def fixed(i):return b+i<min(len(a),len(c))
  e=dict(**key,event=count,b=b,t=t,first_block_event=int(b not in used),first_diff=j,nswap=len(L),same=int(all(z[h.index(i)]==u[h.index(i)] for i in S)),forced=int(max(p)<.9),defer=fmt(L),advance=fmt(R),retained=int(all(fixed(i) and a[b+i]==c[b+i] for i in S)),first_in_rem=int(j-b in rem),first_in_swap=int(j-b in S),next_swap=next((k for (s,k),(rw,_) in B.items() if s==b and k>t and set(rw[2])!=set(rw[4])),99),qtext=dec(a[max(0,b):b+32]),rtext=dec(c[max(0,b):b+32]))
  used.add(b)
  obs=[]
  if rem and (b,t+1) in A and (b,t+1) in B:
   qa=A[b,t+1][0];ra=B[b,t+1][0]
   def get(r,i):return r[6][r[5].index(i)],r[7][r[5].index(i)]
   for i in rem:
    if not fixed(i):continue
    l,pl=get(qa,i);w,pw=get(ra,i)
    d=min(abs(i-k) for k in S)
    diff=l!=w
    final=a[b+i]!=c[b+i]
    rec=dict(**key,event=count,b=b,t=t,pos=b+i,dist=d,base=word(z[h.index(i)]),qnext=word(l),rnext=word(w),pq=pl,pr=pw,qfinal=word(a[b+i]),rfinal=word(c[b+i]),flip=int(diff),different=int(final),persist=int(diff and a[b+i]==l and c[b+i]==w),both_next=int(i in qa[4] and i in ra[4]),digit=int(15<=l<=24 or 15<=w<=24),first=int(b+i==j))
    obs.append(rec)
  nb.extend(obs)
  ev.append(dict(**e,n=len(obs),flips=sum(i['flip'] for i in obs),persists=sum(i['persist'] for i in obs),direct=sum(i['persist']*i['both_next'] for i in obs),final=sum(i['different'] for i in obs)))
 pairs.append(dict(**key,control=x['pred'],rank=y['pred'],cq=x['correct'],cr=y['correct'],first_diff=j,qpasses=n,rpasses=m,swaps=sw,matched_swaps=count,matched_no_swap=eq,mismatch=bad,qtrace=str(tf),rtrace=str(rf),qsha=sha(tf),rsha=r.trace_sha))
for name,l in [('pairs',pairs),('events',ev),('neighbors',nb)]:pd.DataFrame(l).to_csv(D/(name+'.csv'),index=False)
print(len(pairs),len(ev),len(nb),pd.DataFrame(pairs)[['swaps','matched_swaps','matched_no_swap','mismatch']].sum())

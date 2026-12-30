from stats import *
from analysis import read,cat,strata
from derive import vec
from collect import tk
def dec(x):return tk.decode(x,skip_special_tokens=False)
def main():
 rows=[];snips=[];counts=[];tests=[]
 for source in ['events','hidden']:
  a=read(source).merge(cat[['uid','mode','sha','length','period','onset','complete']],on='sha')
  a=a[(a.change==1)&(a.bl>=128)&(a.onset>=a.bl+32)].copy()
  a=a[(a.length>=a.bl+256)|(a.complete==1)|(a.period>0)]
  for r in a.itertuples():
   x=vec[r.sha];p=int(r.pos);b=int(r.bl);j=int(r.onset);k=int(r.period)
   t=x[b-128:b];prev=[tuple(t[i:i+8]) for i in range(len(t)-7)]
   duplicate=len(prev)-len(set(prev))
   is_return=r.span>=4 and r.old_span<4
   repeats=0;motif=0
   if is_return:
    left=int(r.offset);right=int(r.span)-left
    for offset in range(max(-left,-3),min(1,right-3)):
     at=p+offset;block=x[at:at+4]
     hits=sum(t[l:l+4]==block for l in range(125))
     repeats=max(hits,repeats)
     if k and any(x[u:u+4]==block for u in range(j,j+k)):motif=1
   soon=int(k>0 and j<b+256)
   rows.append(dict(source=source,mode=r.mode,uid=r.uid,sha=r.sha,kind=r.kind,bl=b,n=r.n,pos=p,period=k,duplicates=duplicate,returned=int(is_return),count=repeats,soon=soon,motif=motif,lag=j-p if k else None))
   if soon and is_return:
    ref=int(r.ref)
    snips.append(dict(source=source,mode=r.mode,uid=r.uid,kind=r.kind,sha=r.sha,n=r.n,pos=p,previous=ref,old=dec([int(r.old)]),new=dec([int(r.new)]),prior=dec(x[ref-10 if ref>=10 else 0:ref+12]),here=dec(x[p-12:p+14]),start=j,lag=j-p,period=k,cycle=dec(x[j:j+min(2*k,90)]),motif=motif,count=repeats))
 z=pd.DataFrame(rows)
 for source,w in z.groupby('source'):
  for group,h in strata(w):
   for state,f in [('all',h),('clean',h[h.duplicates==0]),('repeat',h[h.duplicates>0])]:
    for tag,q in [('other',f[f.returned==0]),('return',f[f.returned==1]),('remote',f[(f.returned==1)&(f['count']==0)]),('single',f[f['count']==1]),('multiple',f[f['count']>=2])]:
     if len(q):counts.append(dict(source=source,group=group,state=state,tag=tag,n=len(q),traces=q.sha.nunique(),tasks=q.uid.nunique(),soon=q.soon.sum(),soon_tasks=q.uid[q.soon==1].nunique(),rate=q.soon.mean(),motif_soon=(q.motif*q.soon).sum()))
   for name,f in [('return',h),('already_repetitive',h),('within_returns',h[h.returned==1]),('multiple',h[h.returned==1])]:
    y=f.soon
    flag=f.returned==1 if name=='return' else (f['count']>=2 if name=='multiple' else f.duplicates>0)
    if not min(flag.sum(),(~flag).sum()):continue
    a=y[flag];b=y[~flag];delta=a.mean()-b.mean()
    wts=np.where(flag,(y-a.mean())/len(a),-(y-b.mean())/len(b))
    ok=min(f.uid[(y==1)&flag].nunique(),f.uid[(y==1)&~flag].nunique())>=5
    info=contrast(pd.factorize(f.uid)[0],delta,wts) if ok else dict(delta=delta)
    tests.append(dict(source=source,group=group,test=name,n1=len(a),n0=len(b),hits1=a.sum(),hits0=b.sum(),**info))
 save(z,'precursor.csv.gz');save(snips,'cycle_examples.csv');save(counts,'near.csv');save(adjust(pd.DataFrame(tests),['source']),'near_tests.csv')
 print(get('near.csv').query('source=="events" and group=="all"').round(5).to_string(index=False))
 print(get('near_tests.csv').query('group=="all"').round(5).to_string(index=False))
if __name__=='__main__':main()

from train import *
from scipy.stats import mannwhitneyu
import train
R=train.R=read('main');T=read('main_traces')
M=col('mode',str);K=col('kind',str);U=col('uid',str)
D=col('ds',str);B=col('block');left=col('remaining');rate=col('rate');ma=col('mae');rank=col('rank');top=col('top_change')
flip=col('flip');pure=col('pure');swap=col('swap');sp=col('swap_pure');ef=col('effect')
strong=rate>=.5;ok=left>=4;idx=np.repeat(np.arange(len(T)),[int(t['gate']) for t in T]);assert np.array_equal(U,np.array([t['uid'] for t in T])[idx])
def mean(a):return float(a.mean()) if len(a) else np.nan
def calc(i):
 n=i.sum();j=i&(rank>=0)
 return dict(n=n,positions=int(left[i].sum()),changes=int(colchange[i].sum()),conf=mean(ma[i]),tokens=mean(rate[i]),high=mean(strong[i]),rank_n=j.sum(),rank=mean(rank[j]),top=mean(top[i]),flip_rate=mean(flip[i]),pure_count=sum0(i&(pure==1)),mixed_count=sum0(i&(pure==0)))
def sum0(x):return int(x.sum())
colchange=col('change');out=[];paired=[];g=[];gg=[];blocks=[];rng=np.random.default_rng(7703)
for kind in ['H35','H64']:
 for m in 'QK':
  a=(K==kind)&(M==m)
  for dim,groups in [('total',{'all':a}),('dataset',{d:D==d for d in set(D[a])}),('depth',{s:(B>=l)&(B<h) for s,l,h in [('0-4',0,4096),('4-8',4096,8192),('8-16',8192,16384),('16-24',16384,24576)]}),('impact',{'high':strong,'low':~strong})]:
   for key,sub in groups.items():
    for cat,c in [('all',a),('Same',flip==0),('Pure',pure==1),('Mixed',pure==0)]:
     j=a&sub&c
     for sample in ['all','4plus']:
      if sample=='4plus':j=j&ok
      if j.any():out.append(dict(kind=kind,mode=m,dim=dim,group=key,cat=cat,sample=sample,**calc(j)))
  for cat,c in [('all',a),('Pure',pure==1),('Mixed',pure==0)]:
   for label,metric in [('tokens',rate),('confidence',ma),('rank',rank),('strong',strong),('flip',flip)]:
    z=a&ok&c&(metric>=0)
    if label=='flip' and cat!='all':continue
    for test in ['depth','impact']:
     if test=='impact' and label!='flip':continue
     one=(B<4096) if test=='depth' else ~strong;two=((B>=4096)&(B<8192)) if test=='depth' else strong
     def averages(w):
      n=np.bincount(idx,weights=w,minlength=len(T));return np.bincount(idx,weights=metric*w,minlength=len(T))/n.clip(1),n
     lo,n=averages(z&one);hi,h=averages(z&two)
     eligible=(n*h>0)
     if test=='depth':eligible&=np.array([int(t['length'])>=8192 for t in T])
     for subgroup in ['all','no_loop'] if kind=='H35' else ['all']:
      use=eligible.copy()
      if subgroup=='no_loop':use&=np.array([t['terminal']=='0' for t in T])
      if not use.any():continue
      dif=(hi-lo)[use];l,r=ci(dif)
      paired.append(dict(kind=kind,mode=m,cat=cat,test=test,metric=label,scope=subgroup,n=use.sum(),first=mean(lo[use]),second=mean(hi[use]),delta=mean(dif),lo=l,hi=r))
for tid,t in enumerate(T):
 i=idx==tid
 for b in np.unique(B[i]):
  ii=np.flatnonzero(i&(B==b));v=ii[ok[ii]]
  blocks.append(dict(key=t['key'],kind=t['kind'],mode=t['mode'],uid=t['uid'],block=int(b),checks=len(ii),eligible=len(v),high=int(strong[v].sum()),peak=max(rate[v],default=-1),flips=int(flip[ii].sum()),pure=sum0(pure[ii]==1),mixed=sum0(pure[ii]==0),net=int(ef[ii].sum()) if t['kind']=='H35' else ''))
 if t['kind']!='H35':continue
 for cat,c in [('all',i),('Pure',pure==1),('Mixed',pure==0)]:
  j=i&ok&c;w=i&ok if cat=='all' else i&ok&(sp==int(cat=='Pure'))
  g.append(dict(uid=t['uid'],mode=t['mode'],ds=t['ds'],control=int(t['control']),h17=int(t['h17']),length=t['length'],cat=cat,n=j.sum(),token=mean(rate[j]),conf=mean(ma[j]),rank=mean(rank[j&(rank>=0)]),high=mean(strong[j]),high_count=strong[j].sum(),flip_per100=100*sum0(j&(flip==1))/max(1,sum0(i&ok)),net100=100*ef[w].sum()/max(1,sum0(i&ok))))
for m in 'QK':
 for cat in ['all','Pure','Mixed']:
  for control in [0,1]:
   for feature in ['high','token','conf','rank','flip_per100','net100']:
    a,b=[np.array([r[feature] for r in g if r['mode']==m and r['cat']==cat and r['control']==control and (r['h17']!=control)==diff and np.isfinite(r[feature])]) for diff in [True,False]]
    if not len(a) or not len(b):continue
    diff=rng.choice(a,(5000,len(a))).mean(1)-rng.choice(b,(5000,len(b))).mean(1)
    l,h=np.percentile(diff,[2.5,97.5])
    gg.append(dict(mode=m,cat=cat,test='fixed' if control==0 else 'spoiled',feature=feature,changed=len(a),baseline=len(b),avg_changed=mean(a),avg_baseline=mean(b),delta=mean(a)-mean(b),lo=l,hi=h,p=mannwhitneyu(a,b,method='asymptotic').pvalue))
v=0
for i,r in enumerate(sorted(gg,key=lambda r:r['p'])):
 v=max(v,min(1,r['p']*(len(gg)-i)));r['holm']=v
for n,r in [('abc',out),('paired',paired),('outcomes',g),('G',gg),('blocks',blocks)]:save(n,r)
print(len(blocks),len(gg),min(r['holm'] for r in gg))

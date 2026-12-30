from measure import *
d=get('pairs.csv.gz')
# Fixed predictions with uncertainty at task level. Keep both quantizers together.
def interval(v,g):
 codes,ids=pd.factorize(g);n=len(ids)
 if n<2:return {}
 v=np.asarray(v,dtype=float)
 sums=np.zeros((n,v.shape[1]));np.add.at(sums,codes,v)
 rng=np.random.default_rng(15701)
 a=rng.multinomial(n,np.full(n,1/n),5000)@sums
 ok=(a[:,1]>0)&(a[:,3]>0);a=a[ok]
 if not len(a):return {}
 delta=a[:,0]/a[:,1]-a[:,2]/a[:,3]
 return dict(low=np.percentile(delta,2.5),high=np.percentile(delta,97.5),nboot=len(a))
out=[]
for name,sub in slices(d):
 for test,yes,no in [('both_neither',sub.change==2,sub.change==0),('one_neither',sub.change==1,sub.change==0),('mixed_pure',sub.kind=='Mixed',sub.kind=='Pure')]:
  if test=='mixed_pure' and not name.startswith('all'):continue
  for label in (['any_change','any_write'] if test=='mixed_pure' else [])+['third','div0','marker','div1','div4','div8','answer_diff']:
   t=sub[(yes|no)&sub[label].notna()].copy()
   a=yes.loc[t.index].values;y=t[label].values.astype(float)
   if min(a.sum(),(~a).sum())==0:continue
   first=y[a].mean();second=y[~a].mean()
   # Task-level comparison conditional on having both groups for the same quantizer.
   t['arm']=a
   v=t.groupby(['uid','mode','arm'])[label].mean().unstack().dropna()
   diff=(v[True]-v[False]).groupby(level=0).mean()
   signs=sign(diff.index,np.sign(diff))
   out.append(dict(group=name,test=test,label=label,n1=a.sum(),k1=int(y[a].sum()),n0=(~a).sum(),k0=int(y[~a].sum()),delta=first-second,
    **interval(np.c_[y*a,a,y*~a,~a],t.uid),matched_tasks=len(diff),matched_mean=diff.mean(),higher=signs.get('plus'),lower=signs.get('minus'),p=signs.get('p')))
save(adjust(pd.DataFrame(out),['test']),'contrasts.csv')
p=get('predictions.csv.gz')
out=[];signed=[];equiv=[]
for route,sub in p.groupby(p.route.str.split('_').str[0]):
 table={m:t.set_index('id').loc[d.id].reset_index() for m,t in sub.groupby('model')}
 for name,z in slices(d):
  if name not in ('all','Pure','Mixed','all_strict','all_nondigit','all_LCB','all_Math','all_K','all_Q'):continue
  j=z.index
  for label in ['early','write']:
   actual=z.dir1 if label=='early' else z.dirW
   valid=actual!=0
   data={m:a.loc[j,['L'+label,'R'+label]].values for m,a in table.items()}
   data['confidence']=1-z[['ptL','ptR']].values
   for m,x in data.items():
    direction=np.sign(x[:,0]-x[:,1]);truth=actual[valid].to_numpy()
    choose=direction[valid]
    correct=choose==truth
    ref=(truth==1)
    if len(truth):
     test=sign(z.uid[valid],correct.astype(int)-ref.astype(int))
     signed.append(dict(route=route,group=name,label=label,model=m,correct=correct.sum(),always_L=ref.sum(),**test))
    if label!='early':continue
    for target,val,score in [('asymmetric',(z.change==1).values,abs(x[:,0]-x[:,1])),('mutual',(z.change==2).values,x.min(1)),('persistent',z.div1.to_numpy(bool),x.mean(1)),('answer',z.answer_diff.to_numpy(),x.mean(1))]:
     ok=np.isfinite(val)
     y=val[ok].astype(bool)
     if not len(y):continue
     value,h=auc(y,score[ok]);codes,ids=pd.factorize(z.uid[ok])
     test=contrast(codes,value-.5,h) if min(y.sum(),(~y).sum())>=5 and len(ids)>=10 else {}
     out.append(dict(route=route,group=name,model=m,target=target,auc=value,n=len(y),pos=y.sum(),**test))
   # Which policy beats always choosing native K4/V4? Ignore tied scores, count them as no change.
   for m,x in data.items():
    direction=np.sign(x[:,0]-x[:,1])
    native=np.where(z.A==z.L,1,-1)
    for subset,gain in [('reviewed',z.clean_gain),('strict',z.strict_gain)]:
     a=direction!=native
     val=np.where(direction==-native,direction,0)*gain
     equiv.append(dict(route=route,group=name,label=label,model=m,subset=subset,switch=int((a&gain.notna()&(direction!=0)).sum()),**sign(z.uid,val)))
save(adjust(pd.DataFrame(out),['route','target']),'pair_scores.csv')
save(adjust(pd.DataFrame(signed),['route','label']),'side_vs_left.csv')
save(adjust(pd.DataFrame(equiv),['route','label','subset']),'vs_A.csv')
print('OK')

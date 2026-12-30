from extract import *
from collections import Counter
def sign(g,y):
 a=y.groupby(g.uid).sum().to_numpy(int)
 ct=Counter({0:1})
 for i in a[a!=0]:
  w=Counter()
  for k,n in ct.items():w[k+i]+=n;w[k-i]+=n
  ct=w
 if sum(a!=0)<4:return np.nan
 return sum(n for k,n in ct.items() if abs(k)>=abs(a.sum()))/sum(ct.values())
c=pd.read_csv('controls.csv')
e=pd.read_csv('directions.csv.gz')
x=e[e.pick & e.conflict].copy()
s=pd.read_csv('steps.csv.gz')
rows=[]
def groups(d):
 yield 'all',d
 for k in ['kind','mode']:
  for key,g in d.groupby(k):yield key,g
 for key,g in d.groupby(['mode','kind']):yield '_'.join(key),g
a=c[c.right_context==0].set_index('id')
b=c[c.right_context==1].set_index('id')
assert len(a)==len(b)==37 and a.uid.equals(b.uid)
g=a[['uid','mode','kind','strict','conflict']].copy()
g['left_first']=a.natural_ok
g['right_first']=b.natural_ok
g['hold_left']=b.forced_ok
g['hold_right']=a.forced_ok
g['left_changed']=b.changed
g['right_changed']=a.changed
g['both_correct']=(a.forced_ok==1)&(b.forced_ok==1)
g['left_gain']=g.left_first-g.right_first
g['cost_difference']=g.left_gain+g.hold_left-g.hold_right
write(g.reset_index(),'paired.csv')
m=x[(x.side=='a')&x.delayed_minus_now.notna()].copy()
m['left_gain']=np.where(m.right_context==1,-m.delayed_minus_now,m.delayed_minus_now)
for name,j,col in [('control_both',g[g.both_correct],'left_gain'),('control_both_strict',g[g.both_correct&g.strict],'left_gain'),
                   ('control_all',g,'cost_difference'),('order_all',m,'left_gain'),('order_outside',m[~m.uid.isin(g.uid)],'left_gain'),
                   ('order_outside_strict',m[~m.uid.isin(g.uid)&m.strict],'left_gain')]:
 for k,v in groups(j):
  y=v[col]
  rows.append(dict(family='direction',sample=name,group=k,n=len(v),tasks=v.uid.nunique(),positive=(y>0).sum(),negative=(y<0).sum(),net=y.sum(),p=sign(v,y)))
# Step 1 is constrained to be one of the initial predictions. Compare first changes with
# other candidates still at risk at the same lag, not with that structural zero.
t=s.merge(x[['id','side','uid','mode','kind','strict','first','changed','wait','p0','pos','other']],on=['id','side'],validate='m:1')
t=t[(t.lag>1)&((t['first']==0)|(t.lag<=t['first']))].copy()
t['risk_bin']=pd.cut(t.p0,[0,.25,.5,.75,1],include_lowest=True,labels=False)
t['persistent']=t.change*t.changed
blocks=[]
for variant,sub in [('main',t),('strict',t[t.strict])]:
 for k,u in groups(sub):
  for target in ['change','persistent']:
   # Standardize by simultaneous commits, step, mode, kind, initial confidence and adjacency of the last write.
   strata=['mode','kind','lag','count','risk_bin','near']
   t1=u.groupby(strata+['new_content'])[target].agg(['size','sum']).unstack().dropna()
   if not len(t1):continue
   n0=t1['size'][0];n1=t1['size'][1];s0=t1['sum'][0];s1=t1['sum'][1]
   wt=n0*n1/(n0+n1)
   rate0=(wt*s0/n0).sum()/wt.sum();rate1=(wt*s1/n1).sum()/wt.sum()
   sel=u.join(t1['size'].add_prefix('n'),on=strata,how='inner')
   # Resample entire tasks and recalculate common-support overlap weights in every sample.
   ids=np.unique(sel.uid);si=pd.factorize(pd.MultiIndex.from_frame(sel[strata]))[0]
   ix=pd.factorize(sel.uid)[0];r=sel.new_content.to_numpy();y=sel[target].to_numpy()
   rng=np.random.default_rng(153002)
   vals=[]
   if len(ids)>=10:
    for _ in range(5000):
     z=rng.multinomial(len(ids),np.ones(len(ids))/len(ids))[ix]
     b=np.bincount(si*2+r,weights=z).reshape(-1,2)
     h=np.bincount(si*2+r,weights=z*y).reshape(-1,2)
     den=np.maximum(b.sum(1),1)
     w=(b[:,0]*b[:,1]/den).sum()
     if w>0:vals.append(((h[:,1]*b[:,0]-h[:,0]*b[:,1])/den).sum()/w)
   lo,hi=np.quantile(vals,[.025,.975]) if vals else (None,None)
   blocks.append(dict(sample=variant,group=k,target=target,all_steps=len(u),matched_steps=len(sel),tasks=len(ids),strata=len(t1),events0=s0.sum(),
     events1=s1.sum(),total0=n0.sum(),total1=n1.sum(),rate0=rate0,rate1=rate1,delta=rate1-rate0,lo=lo,hi=hi))
df=pd.DataFrame(rows)
p=df.p.fillna(1).sort_values()
df.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(df),0,-1)))
df.loc[df.p.isna(),'holm']=np.nan
write(df,'direction_checks.csv')
write(blocks,'lag_matched.csv')
print(df.query('group=="all" or sample=="control_both"').to_string(index=False))
print(pd.DataFrame(blocks).query('group in ["all","Pure","Mixed"] and target=="change"').round(3).to_string(index=False))

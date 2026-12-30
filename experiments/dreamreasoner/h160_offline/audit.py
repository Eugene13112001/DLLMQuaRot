from stats import *
from analysis import main,strata,read,cat
from derive import vec
from collect import tk
import unicodedata,re
from scipy.stats import binomtest
def clean(s):return ''.join(unicodedata.normalize('NFKC',s).casefold().split())
def decode(x):return tk.decode(x,skip_special_tokens=False)
def check():
 q=read('casebook');d=read('comparisons').query('cohort=="primary" and rule=="return4"').set_index('id')
 c=get('controlled.csv').set_index('key')
 out=[]
 for r in q[q.returned==1].itertuples():
  row=c.loc[r.case] if r.controlled else d.loc[r.id]
  f=r.anchor+'_';o='A_' if r.anchor=='B' else 'B_'
  x=vec[row[f+'sha']];y=vec[row[o+'sha']]
  b=int(row.bl);i=int(r.pos);l=int(row[f+'offset'])
  start=i-min(r.span-1,l);pat=x[start:start+r.span]
  assert decode(pat)==r.phrase and len(pat)>=4
  surface=clean(r.phrase); lexical=len(re.findall(r'\w+',r.phrase))
  moved=surface in clean(decode(y[b:b+64]))
  same_token=clean(r.old)==clean(r.new)
  # Verify whether any four-token sequence containing the decision also occurs in the other continuation.
  contained=any(x[j:j+4]==y[k:k+4] for j in range(max(start,i-3),min(start+r.span-4,i)+1) for k in range(b,min(b+61,len(y)-3)))
  out.append(dict(id=r.id,case=r.case,controlled=r.controlled,uid=r.uid,mode=r.mode,kind=r.kind,phrase=r.phrase,lexical=lexical,normalized=len(surface),moved=int(moved),same_token=int(same_token),shared4=int(contained),delta=r.delta,loop=int(r.period>0)-int(r.other_period>0),cap=r.cap-r.other_cap))
 u=pd.DataFrame(out);save(u,'context.csv')
 sums=[]
 for ctrl,g in u.groupby('controlled'):
  for rule,s in [('raw',g),('shared',g[g.moved==1]),('different',g[g.moved==0]),('words',g[(g.moved==0)&(g.lexical>=2)]),('exclusive',g[(g.moved==0)&(g.same_token==0)&(g.shared4==0)&(g.lexical>=2)]),('below',g[g.cap==0])]:
   for group,t in strata(s):
    if not len(t):continue
    for target in ['delta','loop']:
     if t[target].notna().any():sums.append(dict(controlled=ctrl,rule=rule,group=group,target=target,**sign(t.uid,t[target])))
 save(adjust(pd.DataFrame(sums),['controlled','target']),'context_tests.csv')
 print(get('context_tests.csv').query('group=="all" and controlled==0 and target=="delta"').to_string(index=False),flush=True)
def cycles():
 data=[];fits=[];stats=[]
 for source in ['events','hidden']:
  v=read(source).merge(cat[['sha','uid','mode','length','period','onset','complete']],on='sha')
  v=v[v.span.notna()&(v.period>0)&(v.change==1)].copy()
  v['distance']=v.onset-v.bl;v['return4']=(v.span>=4)&(v.old_span<4)
  v['return8']=(v.span>=8)&(v.old_span<8)
  v['touch']=0;v['source']=source
  v['lag']=v.onset-v.pos
  for h,sub in v[(v.distance>=32)&v.return4].groupby('sha'):
   x=vec[h];j=int(sub.onset.iloc[0]);k=int(sub.period.iloc[0])
   loop={tuple(x[i:i+4]) for i in range(j,j+k)}
   for r in sub.itertuples():
    a=int(r.pos)-min(int(r.span-1),int(r.offset))
    v.loc[r.Index,'touch']=int(any(tuple(x[l:l+4]) in loop for l in range(max(a,int(r.pos)-3),min(a+int(r.span)-3,int(r.pos)+1))))
  data.append(v[['sha','source','uid','mode','kind','n','bl','pos','distance','period','onset','lag','span','old_span','return4','return8','touch']])
  w=v[v.distance>=32]
  for group,g in strata(w):
   for near in [256,1024]:
    one=g[g.distance<=near];two=g[(g.distance>near)&(g.distance<=2*near)]
    for label in ['return4','return8']:
     def fraction(a):return a.groupby(['uid','sha'])[label].mean()
     diff=(fraction(one)-fraction(two)).dropna().groupby(level=0).mean()
     sign1=np.sign(diff.round(12));active=(sign1!=0).sum();high=(sign1>0).sum()
     fits.append(dict(source=source,group=group,window=near,label=label,n=len(one),n0=len(two),rate=one[label].mean(),rate0=two[label].mean(),tasks=len(diff),delta=diff.mean(),higher=high,lower=active-high,p=binomtest(high,active).pvalue if active else 1))
   r=g[g.return4]
   stats.append(dict(source=source,group=group,changed=len(g),returns=len(r),traces=r.sha.nunique(),touch=r.touch.sum(),traces_touch=r[r.touch==1].sha.nunique(),near=(r.lag<256).sum(),median=r.lag.median()))
 save(pd.concat(data),'cycles.csv.gz');save(adjust(pd.DataFrame(fits),['source']),'cycle_tests.csv');save(stats,'motif.csv')
 print(get('motif.csv').query('group in ["all","Pure","Mixed"]').to_string(index=False))
 print(get('cycle_tests.csv').query('group=="all" and label=="return4"').round(5).to_string(index=False))
if __name__=='__main__':check();cycles()

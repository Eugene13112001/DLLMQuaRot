from common import *
from scipy.stats import norm
def all5(f):return pd.concat([get(k+'_'+f+'.csv.gz').assign(part=k) for k in ['native','edits']],ignore_index=True)
def holm(p):
 x=p.fillna(1).to_numpy();i=x.argsort()
 return pd.Series(np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)))[np.argsort(i)],index=p.index).where(p.notna())
def pair(d,y):
 v=pd.DataFrame({'u':d.uid,'y':y}).dropna()
 ans=dict(n=len(v),plus=sum(v.y>0),minus=sum(v.y<0),tasks=v.u.nunique())
 if not len(v):return ans
 g=v.groupby('u').y.agg(['sum','size'])
 a,n=g.to_numpy().T; x=a[a!=0]
 rng=np.random.default_rng(15501)
 if np.equal(x,x.astype(int)).all() and np.abs(x).sum()<4500:
  counts=Counter({0:1})
  for val in x.astype(int):
   z=Counter()
   for k,w in counts.items():z[k+val]+=w;z[k-val]+=w
   counts=z
  p=sum(w for k,w in counts.items() if abs(k)>=abs(x.sum()))/sum(counts.values())
 else:
  p=(1+sum(np.count_nonzero(np.abs(rng.choice([-1,1],(1000,len(x)))@x)>=abs(x.sum())-1e-10) for _ in range(20)))/20001
 idx=rng.integers(len(n),size=(5000,len(n)))
 lo,hi=np.percentile(a[idx].sum(1)/n[idx].sum(1)*100,[2.5,97.5])
 return dict(**ans,active=len(x),pp=v.y.mean()*100,lo=lo,hi=hi,p=p)
def by(d):
 yield 'all',d
 for mode,x in d.groupby('mode'):yield mode,x
 if 'kind' in d:
  for kind,x in d.groupby('kind'):yield kind,x
  for (mode,kind),x in d.groupby(['mode','kind']):yield mode+'_'+kind,x
def finish(rows,file,cols):
 o=pd.DataFrame(rows)
 o['holm']=o.groupby(cols).p.transform(holm)
 save(o,file+'.csv')
catalog=pd.concat([get(k+'_catalog.csv') for k in ['native','edits']],ignore_index=True)
catalog['primary']=~catalog.sha.duplicated()
save(catalog,'inventory.csv')
def unique(d):return d[d.key.isin(catalog[catalog.primary].key)].copy()
s=get('pairs.csv.gz');m=s[s.conflict]
out=[]
for k,g in [('all1944',s),('conflict',m),('strict',m[m.strict]),('end',m[m.end]),('end_strict',m[m.end&m.strict]),('last4',m[m.R>=28]),('end_digit',m[m.end&m.digit]),('end_digit_strict',m[m.end&m.digit&m.strict]),('digit',m[m.digit]),('cue',m[m.cue]),('cue_end',m[m.cue&m.end]),('either_end',m[(m.cue|m.digit)&m.end]),('either_end_strict',m[(m.cue|m.digit)&m.end&m.strict]),('eq',m[m['eq']]),('end_noncue',m[m.end&~(m.cue|m.digit)]),('earlier',m[~m.end])]:
 for name,d in by(g):
  for endpoint,v in [('left_first_grade',d.left_gain),('preserve',d.preserve),('left_more',d.direction)]:
   out.append(dict(sample=k,group=name,metric=endpoint,states=len(d),distinct_text=sum(d.Ltext!=d.Rtext),**pair(d,v)))
finish(out,'paired_tests',['metric'])
a=all5('checks')
a['end']=a.R>=24
a['pattern']=np.select([a['eq'],a.logic|a.bridge,a.digit],['right_eq','logic','digit'],'rest')
a['repeat']=a.duplicated(['uid','mode','state','right_first'])
save(a.groupby(['part','mode','kind','repeat','end','pattern','right_first']).agg(n=('uid','size'),tasks=('uid','nunique'),changes=('changed','sum'),rate=('changed','mean')).reset_index(),'gate_counts.csv')
raw=all5('timeline')
# Same text repeated by different policies does not constitute a fresh mathematical calculation.
e=unique(raw[raw.clean & ~raw.duplicate])
e['length']=e.expected.astype(str).str.len()
e['err']=e.error
save(e.groupby(['part','mode','kind','end','timing']).err.agg(['size','sum','mean']).reset_index(),'equation_counts.csv')
out=[];coh=[]
for sample,d in [('all',e),('native',e[e.part=='native']),('edits',e[e.part=='edits']),('end',e[e.end]),('earlier',e[~e.end]),('visible',e[e.equal_visible]),('visible_end',e[e.equal_visible&e.end]),('dedup',e.drop_duplicates(['uid','mode','x','op','y','value','timing'])),('add_sub',e[e.op!='*']),('no_training',e[~e.uid.str.startswith('train/')]),('single_digit',e[e.length==1])]:
 for grp,g in by(d.drop(columns='kind')):
  h=g[g.timing!='tie']
  x=h[h.timing=='before'];y=h[h.timing=='after']
  if not len(x)*len(y):continue
  # Matched estimand: same task, quantizer, arithmetic type and digit count.
  for level,match in [('task',['uid','mode']),('math',['uid','mode','op','length'])]:
   tmp=h.groupby(match+['timing']).err.mean().unstack().dropna().reset_index()
   effect=tmp.before-tmp.after
   out.append(dict(sample=sample,group=grp,match=level,early=len(x),early_bad=x.error.sum(),late=len(y),late_bad=y.error.sum(),raw_pp=(x.error.mean()-y.error.mean())*100,**pair(tmp,effect)))
   if sample=='all' and grp=='all':coh.append(tmp.assign(match=level))
save(pd.concat(coh),'matched_tasks.csv')
finish(out,'equation_tests',['match'])
w=all5('waiting')
w=unique(w[w.clean & ~w.duplicate])
w['single']=w.other_writes==0
v=w[w.single]
z=v[v.equal_visible]
q=z[z.end]
save(q,'right_cases.csv')
save(w[w.kind!='unlabelled'],'typed_digits.csv')
most=q.groupby('uid').size().nlargest(2).index
hist=all5('path')
hist=unique(hist[hist.clean & ~hist.duplicate])
# Last previous single-position write for the same masked digit. Never allow the result or another operand to be the control.
g=hist[(hist.writes==1)&(hist.rel<0)&(hist.group=='other')]
keys=['part','key','b','slot','eq','r0']
target=hist[(hist.group=='last_operand')&(hist.writes==1)]
out=[]
for name,d in [('all',w),('single',v),('single_visible',z),('end',q),('end_rest',q[~q.uid.isin(most)]),('end_equal_digit',q[q.prior.str.fullmatch('[0-9]',na=False)]),('earlier',z[~z.end]),('end_native',q[q.part=='native']),('end_edits',q[q.part=='edits']),('end_unique',q.drop_duplicates(['uid','mode','eq','slot'])),('end_equation_once',q.drop_duplicates(['uid','eq'])),('typed',w[w.kind!='unlabelled'])]:
 for label,h in by(d.drop(columns='kind') if name!='typed' else d):
  for col in ['delta','final_delta']:
   out.append(dict(sample=name,group=label,metric=col,**pair(h,h[col])))
for visible in (False,True):
 c=g[g.equal_visible] if visible else g
 j=target[target.equal_visible] if visible else target
 t=j.merge(c.sort_values('n').drop_duplicates(keys,keep='last')[keys+['delta','n','prior','post','truth_before']],on=keys,validate='1:1',suffixes=['','_control'])
 t['gap']=t.delta-t.delta_control
 save(t,'placebo_'+str(visible)+'.csv')
 for name,d in [('all',t),('end',t[t.end]),('earlier',t[~t.end])]:
  for label,h in by(d.drop(columns='kind')):
   out.append(dict(sample='matched_'+str(visible)+'_'+name,group=label,metric='gap',**pair(h,h.gap)))
finish(out,'waiting_tests',['metric'])
save(hist.groupby(['part','mode','kind','group','equal_visible','end','writes']).delta.agg(['sum','size','mean']).reset_index(),'path_summary.csv')
save(pd.concat([get(k+'_catalog.csv') for k in ['native','edits']]).groupby(['archive','mode','source']).agg(files=('key','size'),checks=('usable','sum'),tasks=('uid','nunique'),steps=('steps','sum')).reset_index(),'coverage.csv')
o=[]
d=get('prospective.csv')
for category,f in [('pre',d),('retrospective',z)]:
 for label,h in [('all',f),('end',f[f.end]),('early',f[~f.end]),('two_largest_out',f[~f.uid.isin(f.groupby('uid').size().nlargest(2).index)])]:
  for grp,r in by(h.drop(columns='kind')):
   for col in ['delta','final_delta']:
    o.append(dict(dataset=category,group=grp,sample=label,endpoint=col,**pair(r,r[col])))
 for grp,r in by(f.drop(columns='kind')):
  for col in ['delta','final_delta']:
   c=r.groupby(['uid','mode','end'])[col].mean().unstack().dropna().reset_index()
   if True in c and False in c:o.append(dict(dataset=category,group=grp,sample='edge_vs_earlier',endpoint=col,**pair(c,c[True]-c[False])))
finish(o,'edge_tests',['dataset','endpoint'])
o=[]
l=d[d['first']=='left']
for name,v in [('distinct',l[l.unique_expression] if 'unique_expression' in l else l[~l.duplicated(['uid','mode','pattern','operand'])]),('close',l[(l.p-l.p_left).abs()<=.02]),('top2',l[l.rank_right<=2]),('edge_no_two',l[l.end&~l.uid.isin(l.groupby('uid').size().nlargest(2).index)]),('control',l[l.prev_delta.notna()])]:
 for group,r in [('all',v),('end',v[v.end])]:
  y=r.delta-r.prev_delta if name=='control' else r.delta
  o.append(dict(family='sensitivity',sample=name,group=group,**pair(r,y)))
finish(o,'robustness',['family'])
print('OK',len(m),len(a),len(e),len(q),len(w))

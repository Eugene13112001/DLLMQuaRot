from analysis import *
p=get('paired_scored.csv.gz')
m=dict(zip(p.id,p.slot))
rows=[]
for i,x,y in map(js.loads,gzip.open(src(137,'blocks.jsonl.gz'))):
 if i not in m:continue
 r=p.iloc[m[i]]
 o=dict(id=i)
 for arm in [x,y]:
  h,t,prob,chosen,wr,_=arm[0]
  assert len(chosen)==1 and len(arm)>=2
  j=chosen[0];side='L' if j==r.L else 'R'
  partner=r.R if j==r.L else r.L
  hh,tt,pp=arm[1][:3]
  assert set(hh)==set(h)-{j}
  rest=sorted(set(hh)-{partner})
  flip=lambda k:int(t[h.index(k)]!=tt[hh.index(k)])
  assert flip(partner)==(r.Rearly if side=='L' else r.Learly)
  o['rest']=len(rest)
  o[side+'edits']=sum(flip(k) for k in rest)
  o[side+'postp']=pp[hh.index(partner)]
  o[side+'nextid']=tt[hh.index(partner)]
 rows.append(o)
s=p.merge(pd.DataFrame(rows),on='id',validate='1:1').copy()
s['influence']=np.sign(s.Ledits-s.Redits)
s['frac_diff']=(s.Ledits-s.Redits)/s.rest.replace(0,np.nan)
save(s[['id','state','mode','kind','uid','conflict','rest','Ledits','Redits','Lpostp','Rpostp','Lnextid','Rnextid','influence','frac_diff','left_gain']],'spill.csv.gz')
out=[]
for k,g in slices(s,True):
 w=g[g.influence!=0]
 y=w.left_gain*w.influence
 for policy,choice in [('more',np.ones(len(w))),('avoid_higher_delay_risk',np.sign(w.transfer_combined_changed_L-w.transfer_combined_changed_R)),('basic',np.sign(w.transfer_basic_changed_L-w.transfer_basic_changed_R)),('layer35',np.sign(w.paired_35_changed_L-w.paired_35_changed_R))]:
  value=y if policy=='more' else w.influence*choice
  out.append(dict(group=k,policy=policy,eligible=sum(g.rest>0),unequal=len(w),Lmore=sum(w.influence>0),Rmore=sum(w.influence<0),plus=sum(value>0),minus=sum(value<0),**test(w,value)))
o=pd.DataFrame(out);o['holm']=o.groupby('policy').p.transform(holm)
save(o,'spill_tests.csv')
print(o[(o.group.isin(['pooled_end','conflict','strict','pooled_Pure','pooled_Mixed']))&(o.policy=='more')].round(3).to_string(index=False))
print(s[s.id.isin([78,300,2208,2271,521,1952,4583])][['id','rest','Ledits','Redits','Lpostp','Rpostp','Learly','Rearly']].round(3).to_string(index=False))

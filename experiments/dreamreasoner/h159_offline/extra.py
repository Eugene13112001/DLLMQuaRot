import extract as e
from common import *
u=e.allpairs.copy()
assert u.id.is_unique and u.slot.is_unique
joined=u.merge(e.d[e.keys].reset_index(),on=e.keys,how='left',validate='m:1')
todo=joined[joined['index'].isna()].copy()
tmp=[]
for j,((key,n),g) in enumerate(todo.groupby(['key','n'])):
 for idx in g.index:
  e.lookup[key]=todo.loc[[idx]]
  r=e.iv[e.iv.key==key].iloc[0]
  b,_,_=e.one(r)
  assert len(b)==1 and b.idx.iloc[0]==idx
  tmp.append(b)
 if j%10==0:print(j,flush=True)
q=pd.concat(tmp)
save(q,'extra.csv.gz')
save(u,'fullpairs.csv.gz')
assert len(q)==30
print('additional pair links',len(q))

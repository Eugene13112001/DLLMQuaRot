"""One task per slot. Never use final answer, H17 success or future token changes."""
from compare import read,save,D
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from itertools import product
u=read('eligible.csv.gz')
classes=['clean','token_only','Pure','Mixed']
assert (u.prior==0).all()
slots=list(product(classes,[0,1,2,3],['code','math']))
ids=sorted(u.uid.unique())
ix={x:i for i,x in enumerate(ids)}
cost=np.full((len(slots),len(ids)),1e9)
choice={}
def best(t):
    t=t.sort_values(['has_anchor','sources','complete','block','context'],ascending=[False,False,False,True,True])
    return pd.concat([t.groupby(['mode','band']).head(2),t[t.context.duplicated(keep=False)]]).drop_duplicates('context_mode')
u['context_mode']=u.context+u['mode']
for (uid,kind),g in u.groupby(['uid','kind']):
    if g['mode'].nunique()<2:continue
    a=best(g) if len(g)>14 else g
    for q,k in product(a[a['mode']=='Q'].itertuples(),a[a['mode']=='K'].itertuples()):
        if q.ids_sha!=k.ids_sha:continue
        for i,(label,depth,domain) in enumerate(slots):
            if label!=kind:continue
            val=(10000*(int(not q.has_anchor)+int(not k.has_anchor))
                 +180*(q.domain!=domain)+120*(abs(q.band-depth)+abs(k.band-depth))
                 +50*(q.band!=k.band)-100*(q.context==k.context)
                 -15*((q.sources>1)+(k.sources>1))+10*(q.src!=k.src)
                 +3*(q.complete==0)+3*(k.complete==0)
                 +abs(np.log2((q.block+32)/(k.block+32)))+.01*(q.block+k.block)/24576)
            j=ix[uid]
            if val<cost[i,j]:
                cost[i,j]=val;choice[i,j]=(q.Index,k.Index)
ii,jj=linear_sum_assignment(cost)
assert len(ii)==32 and cost[ii,jj].max()<1e9
selected=[]
for i,j in zip(ii,jj):
    g=u.loc[list(choice[i,j])].copy()
    g['pair_id']=int(i+1);g['same_input']=int(g.context.nunique()==1)
    g['pilot_id']=['P%02d_%s'%(i+1,m) for m in g['mode']]
    selected.append(g)
x=pd.concat(selected)
assert len(x)==64 and x.uid.nunique()==32 and (x.groupby(['mode','kind']).size()==8).all()
print(x.groupby(['mode','kind','src']).size())
print(x.groupby(['kind','domain']).size())
print(x.groupby(['mode','band']).size())
print('same input',x.same_input.sum()//2,'anchors',x.has_anchor.sum(),'repeat',sum(x.sources>1))
print(x.pivot(index=['pair_id','uid','kind'],columns='mode',values='block').to_string())
save(x.drop(columns='context_mode'),'pilot64.csv')

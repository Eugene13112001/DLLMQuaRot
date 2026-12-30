"""Separate retrospective benchmark supplement and replay accounting, no GPU work."""
import pandas as pd,numpy as np,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
x=read('candidates.csv.gz')
b=read('baseline.csv')
prev=read('previous.csv');r=read('recovered.csv')
v=x.query("src=='H82' and gate==1 and new==1 and kind=='Mixed' and ~historical and bf=='B'").copy()
v=v[~v.state.isin(set(r.state)|set(prev.state))].copy()
def rank(k):return hashlib.sha256(('13102/'+str(k)).encode()).hexdigest()
v['hash']=v.state.map(rank)
v=v.sort_values('hash').drop_duplicates(['key','block'])
v['round']=v.groupby(['uid','mode']).cumcount()+1
v=v[v.groupby(['uid','round']).key.transform('size')==2].copy()
v['order']=v.uid.map(rank)
v=v.sort_values(['round','order','mode'])
v['pair_no']=np.arange(len(v))//2+1
assert v.pair_no.max()>=225
v['job']='D131_'+v.exact.str.slice(0,24)
v['branch']=np.where(v.chosen=='A','B','A')
v['open_pos']=np.where(v.chosen=='A',v.B,v.A)
v['write_token']=np.where(v.chosen=='A',v.tokB,v.tokA)
v['trace_sha']=v.key.map(read('inventory.csv').set_index('key').sha)
for lv in [128,256]:
    goal=lv-v['mode'].map(b[b.kind=='Mixed'].set_index('mode').raw)
    v['minimum_'+str(lv)]=v.pair_no<=goal
    v['paired_'+str(lv)]=v.pair_no<=goal.max()
v=v.drop(columns=['hash','order'])
v.to_csv(D/'diagnostic.csv',index=False)
print(v.groupby('mode')[['minimum_128','paired_128','minimum_256','paired_256']].sum())
print(v[v.paired_128].uid.nunique(),v.pair_no.max())
p=read('plan.csv')
est=[]
for lv in [64,128,234,256,263]:
    a=p[p.quartet<=lv]
    for (m,k),z in a.groupby(['mode','kind']):
        y=b[(b['mode']==m)&(b.kind==k)].iloc[0]
        est.append(dict(level=lv,mode=m,kind=k,n=len(z),tasks=z.uid.nunique(),expected=len(z)*y.yield_known,
            lower_scenario=len(z)*y.low_scenario,median_block=z.block.median(),bf_B=int(z.bfB.sum())))
    print(lv,len(a),a.groupby('key').n.max().sum(),a.n.sum())
pd.DataFrame(est).to_csv(D/'stages.csv',index=False)
# Freeze the held-out split and enumerate unused H64 cases.
iv=read('inventory.csv')
t=x[x.src=='H64'].copy()
t['in_plan']=t.state.isin(p.state)
tasks=t.groupby(['uid','split','mode']).agg(candidates=('n','size'),gates=('gate','sum'),selected=('in_plan','sum')).reset_index()
tasks.to_csv(D/'tasks.csv',index=False)
print(tasks[tasks.selected==0])

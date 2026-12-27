import pandas as pd,numpy as np
P,E,N=[pd.read_csv(x+'.csv',keep_default_na=False) for x in ('pairs','events','neighbors')]
p,e,n=[x.query("sample=='main'").copy() for x in (P,E,N)]
K=['id','method'];J=K+['event']
e['anyflip']=e.flips.gt(0);e['anypersist']=e.persists.gt(0)
e['df']=e.first_in_rem+e.first_in_swap
n['range']=pd.cut(n.dist,[0,1,3,7,32],labels=['1','2-3','4-7','8+'])
def table(d,cols):
 return d.groupby(cols,observed=True).agg(n=('flip','size'),changed=('flip','sum'),rate=('flip','mean'),survived=('persist','sum'),different=('different','sum'))
if __name__=='__main__':
 print(P.groupby('sample')[['swaps','matched_swaps']].agg(['size','sum']))
 print(e[['same','forced','retained','first_in_rem','first_in_swap','anyflip','anypersist','flips','persists','direct','final','n']].sum())
 print(e.query('event==1').groupby('effect')[['anyflip','anypersist','first_in_rem','first_in_swap']].agg(['size','sum']).to_string())
 print(table(n,['method','range']))
 print(table(n[n.event==1],'range'))
 print(e.query('df==1 and first_block_event==1').groupby('effect')[['retained','first_in_rem','first_in_swap','anyflip']].agg(['size','sum']).to_string())
 print(n.query('first==1 and persist==1 and effect!=0').to_string(index=False)[:1200])
 print(e.query('df==1 and first_block_event==1').shape)

"""Stress test for the exploratory E_net finding. Evaluate Q-K interaction directly."""
from common import *
d=pd.read_csv(D/'events.csv').dropna(subset=['delta','persist128'])
b=np.load(D/'bootstrap.npz')
w=b['weights'].astype('f')
rows=[];boot=[]
for name,sub in [('all',d),('BF_topB',d[d.bf_first==d.B]),('through128',d[d.no_followup]),('H130',d[d.origin=='H130']),('H131',d[d.origin=='H131']),
                 ('task_equal',d),('first_graded',d.sort_values(['bl','step','row']).drop_duplicates(['uid','mode'])),('same_task',d[d.uid.isin(d.groupby('uid')['mode'].nunique().loc[lambda x:x==2].index)])]:
    lookup={};r={'scope':name}
    for q in ['K','Q']:
        for k in [1,0]:
            h=sub[(sub['mode']==q)&(sub.persist128==k)]
            r[q+str(k)+'_win']=h.fixed.sum();r[q+str(k)+'_loss']=h.spoiled.sum()
            a=h.groupby('uid').delta
            v=a.mean().reset_index().groupby('uid').delta if name=='task_equal' else a
            tab=v.agg(['sum','size']).reindex(b['uid'],fill_value=0).to_numpy('f')
            r[q+str(k)+'_n']=len(h)
            vals=np.vstack([tab.sum(0),w@tab])
            lookup[q,k]=np.divide(vals[:,0],vals[:,1],where=vals[:,1]>0,out=np.full(len(vals),np.nan))
        lookup[q]=lookup[q,1]-lookup[q,0]
    lookup['KminusQ']=lookup['K']-lookup['Q']
    for label in ['Q','K','KminusQ']:
        a=lookup[label];point=a[0];u=a[1:];u=u[np.isfinite(u)]
        r[label]=point;r[label+'_lo'],r[label+'_hi']=np.quantile(u,[.025,.975])
        r[label+'_p']=(1+(abs(u-point)>=abs(point)-1e-10).sum())/(1+len(u))
        boot.append(a)
    rows.append(r)
s=pd.DataFrame(rows)
save(s,'robust.csv');np.save(D/'robust_boot.npy',np.array(boot))
print(s[['scope','Q','K','K_lo','K_hi','KminusQ','KminusQ_p']].round(4).to_string(index=False))
print(rows[0])

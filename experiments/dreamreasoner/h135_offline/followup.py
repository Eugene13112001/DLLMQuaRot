"""Sensitivity to observation time, tied outcomes, final writes and repeated tasks."""
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,gzip
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'))
def save(rows,n):pd.DataFrame(rows).to_csv(D/(n+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
x=read('timing').query('main==1').copy()
j=np.load(D/'bootstrap.npz')
uid=j['tasks'];W=j['counts'].astype(float);reps=len(W)
def infer(v,y):
    y=y[np.isfinite(y)]
    if not len(y) or len(y)<.95*reps or np.std(y)<1e-12:return {}
    return dict(lo=np.quantile(y,.025),hi=np.quantile(y,.975),p=(1+(abs(y-v)>=abs(v)-1e-9).sum())/(1+len(y)))
def holm(r):
    a=pd.DataFrame(r)
    p=a.p.fillna(1).sort_values()
    a.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    a.loc[a.p.isna(),'holm']=np.nan
    return a
def effects(y):
    return y.groupby('uid').delta.agg(['sum','size']).reindex(uid,fill_value=0).to_numpy(float)
def scopes(t):
    yield 'All','All',t
    for q in ['K','Q']:
        for k in ['Pure','Mixed']:yield q,k,t[(t['mode']==q)&(t.kind==k)]
def counts(a):
    return dict(n=len(a),tasks=a.uid.nunique(),fixed=int((a.delta>0).sum()),spoiled=int((a.delta<0).sum()),ties=int((a.delta==0).sum()))
def compare(y,col,tag):
    u=y[y[col]=='late'];v=y[y[col]=='immediate']
    a=effects(u);b=effects(v)
    p=100*(u.delta.mean()-v.delta.mean())
    out=dict(tag=tag,n_late=len(u),n_early=len(v),net_late=int(u.delta.sum()),net_early=int(v.delta.sum()),diff_pp=p)
    if min([v.uid.nunique(),u.uid.nunique()])>=10 and min(u[u.delta!=0].uid.nunique(),v[v.delta!=0].uid.nunique())>=3:
        s=W@np.column_stack([a,b])
        with np.errstate(divide='ignore',invalid='ignore'):
            out.update(infer(p,100*(s[:,0]/s[:,1]-s[:,2]/s[:,3])))
    return out
rows=[];ds=[];matched=[];pairs=[]
x['max_wait']=x[['a_wait','b_wait']].max(axis=1)
x['min_wait']=x[['a_wait','b_wait']].min(axis=1)
x['final_side']=np.array(['neither','b','a','both'])[2*x.a_changed+x.b_changed]
x['order']=np.where(x.a_first==x.b_first,'same',np.where((x.b_first==0)|((x.a_first>0)&(x.a_first<x.b_first)),'a','b'))
for q,k,y in scopes(x):
    for (f,l),v in y.groupby(['timing','final_side']):ds.append(dict(mode=q,kind=k,phase=f,write=l,**counts(v)))
    for f,wait in [('timing','max_wait'),('a_phase','a_wait'),('b_phase','b_wait')]:
        for tag,z in [('wrong_A',y[y.goldA==0]),('right_A',y[y.goldA==1]),('either_pending',y[y[wait]>=2]),('no_mid_edit',y[(y.a_prior_edits==0)&(y.b_prior_edits==0)])]:
            rows.append(dict(mode=q,kind=k,measure=f,**compare(z,f,tag)))
        for tag,cols in [('same_wait',['mode','kind',wait]),('same_task',['mode','kind','uid'])]:
            # Standardize to the distribution of late events with immediate controls.
            strata=[];t=y[y[f].isin(['late','immediate'])]
            for key,m in t.groupby(cols):
                late=m[m[f]=='late'];soon=m[m[f]=='immediate']
                if not len(late) or not len(soon):continue
                strata.append([len(late),len(soon),late.delta.sum(),soon.delta.sum(),len(late)*(late.delta.mean()-soon.delta.mean())])
                pairs.append(dict(mode=q,kind=k,measure=f,tag=tag,stratum=str(key),n_late=len(late),net_late=late.delta.sum(),n_early=len(soon),net_early=soon.delta.sum()))
            if strata:
                n,m,l,s,e=np.sum(strata,axis=0)
                matched.append(dict(mode=q,kind=k,measure=f,tag=tag,strata=len(strata),n_late=n,n_early=m,net_late=l,net_early=s,standardized_pp=100*e/n))
save(holm(rows),'conditional');save(ds,'write_outcomes');save(matched,'matched');save(pairs,'strata')
print(pd.DataFrame(matched).query("mode=='All'").to_string(index=False))
print(holm(rows).query("mode=='All'").round(3).to_string(index=False))
# Retain a row per outcome-changing comparison for inspection, including the direction of delay.
save(x[x.delta!=0].sort_values(['timing','mode','kind','uid']),'flips')
save(x[(x.a_first>=2)|(x.b_first>=2)].sort_values(['mode','kind','uid']),'delayed')
print(x[x.delta!=0].shape,len(x[(x.a_first>=2)|(x.b_first>=2)]))

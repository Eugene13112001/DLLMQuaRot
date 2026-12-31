"""Independent LP sanity check of the relaxed four outcomes, plus H174 identities."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax
import json
import pandas as pd

def bounds(p,e):
    # Rows and columns sorted: reference winner is (0,0).
    top=p[:,0]
    t=top*np.exp(-e)
    L=t/np.minimum(t[:,None],p).sum(axis=1)
    U=top/(top+(1-top)*np.exp(-e))
    return L,U

def outcomes(p,e):
    L,U=bounds(p,e)
    change=p[0,0]*np.exp(-e[0])<p[0,1]-1e-10
    other=U[1:].max()>L[0]+1e-10
    b=p[0,1]
    win=b/(b+(1-b)*np.exp(-e[0]))>L[1:].max()+1e-10
    return [True,other,change and win,change and other]

def feasible(p,e,T,P):
    # q are normalized non-negative probabilities, with a final variable for strict slack.
    n,v=p.shape
    m=n*v
    I=np.eye(m+1)
    R=I[:-1].reshape(n,v,-1)
    eq=R.sum(axis=1)
    constraints=[]
    for j in range(n):
        for a in range(v):
            for b in range(v):
                if a!=b:
                    constraints.append(R[j,a]*p[j,b]-np.exp(e[j])*R[j,b]*p[j,a])
    for u in (range(1,v) if T else [0]):
        inside=[R[0,b]-R[0,u]+I[-1] for b in range(v) if b!=u]
        alternatives=range(v,m) if P else [None]
        for j in alternatives:
            cross=[I[k]-I[j]+I[-1] for k in range(m) if k!=j] if P else [I[k]-I[u]+I[-1] for k in range(v,m)]
            A=constraints+inside+cross
            sol=linprog(-I[-1],A_ub=A,b_ub=np.zeros(len(A)),A_eq=eq,b_eq=np.ones(n),
                bounds=[(0,None)]*m+[(None,None)],method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            assert sol.success
            if -sol.fun>1e-8:return True
    return False

def verify():
    rng=np.random.default_rng(17431)
    cells=['00','01','10','11']
    out=[]
    for i in range(122):
        n,v=2+i%2,2+i%3
        p=np.sort(softmax(rng.normal(size=(n,v)),axis=1),axis=1)[:,::-1]
        p=p[np.argsort(-p[:,0])]
        e=rng.uniform(0,2,n)
        if i%10==0:e*=0
        if i%10==1:e[0]=np.log(p[0,0]/p[0,1])
        if i%10==2:
            e*=0
            e[1]=np.log(p[0,0]/(1-p[0,0]))-np.log(p[1,0]/(1-p[1,0]))
        if i>=120:
            p=np.array([[.50,.49,.01],[.40,.33,.27]]) if i==120 else np.array([[.90,.10],[.85,.15]])
            e=np.array([.04,0.]) if i==120 else np.array([2.3,0.])
        pred=outcomes(p,e)
        got=[feasible(p,e,int(s[0]),int(s[1])) for s in cells]
        assert pred==got,(i,p,e,pred,got)
        out.append(got)
    assert out[-2]==[True,False,True,False] and out[-1]==[True,True,False,True]
    totals=np.sum(out,axis=0)
    return dict(seed=17431,panels=len(out),checks=4*len(out),mismatch=0,feasible=dict(zip(cells,map(int,totals))))

def archive():
    # Raw per-platform counts from the existing H174 analysis. Descriptive only.
    v=pd.read_csv('out/h174_joint_risk/summary.csv')
    v=v[(v.src=='all')&(v.gate=='all')]
    assert len(v)==2
    ans=[]
    for a in v.itertuples():
        assert a.one==a.neither+a.token_only+a.position_only+a.both
        d=a.both/a.top_changed-a.position_only/(a.one-a.top_changed)
        for k,r in [('min',a.definite),('max',a.possible)]:
            # Possible equality is conservatively included only in upper endpoint.
            assert 0<=r<=a.token_only
            ans.append(dict(mode=a.mode,endpoint=k,n=a.one,T=a.top_changed,P=a.rank_changed,TP=a.both,
                recovered=r,conditional_gap=d,recovery_given_T=r/a.top_changed,
                fixed_token_gap=d+r/a.top_changed,union=a.one-a.neither))
    return pd.DataFrame(ans)

if __name__=='__main__':
    dest=Path('out/h174_novelty')
    dest.mkdir(exist_ok=True,parents=True)
    r=verify()
    print(r)
    (dest/'lp.json').write_text(json.dumps(r,indent=2))
    t=archive()
    print(t.to_string(index=False))
    t.to_csv(dest/'decomposition.csv',index=False)

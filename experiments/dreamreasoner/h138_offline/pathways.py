"""Descriptive decomposition after +1. These post-choice fields never enter prediction."""
from cohort import *
v=read('joined_predictions.csv')
m={i:(a,b) for i,a,b in lines('blocks')}
past={(k,n):prev for k,n,b,s,ph,prev,cur in lines('prior')}
base=read('timing.csv').set_index('id')
def block(path):return {j:v for h,t,p,c,w,q in path for j,v in zip(c,w)}
def edits(path):
    return sum(int(set(c)!=set(q) or any(t[h.index(j)]!=v for j,v in zip(c,w))) for h,t,p,c,w,q in path[1:])
rows=[]
for r in v.itertuples():
    l,h=m[r.id];x,y=(l,h) if r.target_A else (h,l)
    a,b=block(x),block(y);assert a.keys()==b.keys()
    assert a[r.pos]==r.at1 and b[r.pos]==r.wait_token
    rem=set(a)-{r.pos,r.other};d=[k for k in a if a[k]!=b[k]]
    t=base.loc[r.id];prev=past[t.left,t.ln][-1]
    flips=[j for j in sorted(rem) if x[1][1][x[1][0].index(j)]!=y[1][1][y[1][0].index(j)]]
    sel=next(j for j,u in enumerate(y) if r.pos in u[3])
    rows.append(dict(id=r.id,mode=r.mode,uid=r.uid,kind=r.kind,prev=prev[3][0],prev_token=prev[4][0],other_token=b[r.other],other_delayed=a[r.other],
       effect=r.effect,changed=r.later_change,other_changed=int(a[r.other]!=b[r.other]),n_third=sum(k in rem for k in d),n_changed=len(d),
       block_diff=int(len(d)>0),third_next=len(flips),wait_steps=sel,edits_now=edits(x),edits_wait=edits(y),free=r.free,
       path='target' if r.later_change else 'partner' if a[r.other]!=b[r.other] else 'third' if d else 'same'))
out=pd.DataFrame(rows);save(out,'paths.csv')
print(pd.crosstab(out.path,out.effect))
print(pd.crosstab([out.free>=0,out.path],out.effect));print(pd.crosstab([out.free>=128,out.path],out.effect))
print(pd.crosstab((out.edits_now+out.edits_wait)==0,out.effect))
res=[]
for name,t in [('all',out),('clean_block',out[out.free>=0]),('clean128',out[out.free>=128]),('no_edits',out[out.free>=99999])]:
    for q,k,g in [('All','All',t),*[(q,k,u) for (q,k),u in t.groupby(['mode','kind'])]]:
        for p,w in g.groupby('path'):
            res.append(dict(scope=name,mode=q,kind=k,path=p,n=len(w),tasks=w.uid.nunique(),help=(w.effect>0).sum(),harm=(w.effect<0).sum(),
                           tie=(w.effect==0).sum(),other_change=w.other_changed.sum(),third_change=(w.n_third>0).sum(),third_next=(w.third_next>0).sum()))
save(res,'paths_summary.csv')

"""Paired probe on the identical third position still masked after either first action."""
from analyze import *
from collections import Counter
import itertools
def exact(u,y):
    c=Counter({0:1})
    for j in pd.Series(y.to_numpy(),index=u.to_numpy()).groupby(level=0).sum():
        if j==0:continue
        z=Counter()
        for v,w in c.items():z[v+j]+=w;z[v-j]+=w
        c=z
    return sum(w for v,w in c.items() if abs(v)>=abs(y.sum()))/sum(c.values())
def adj(d):
    t=pd.DataFrame(d)
    for f,g in t.groupby('scope'):
        p=g.p.fillna(1).sort_values()
        t.loc[p.index,'holm']=np.maximum.accumulate(p.values*np.arange(len(g),0,-1)).clip(max=1)
    t.loc[t.p.isna(),'holm']=np.nan
    return t
m={i:(a,b) for i,a,b in lines('blocks')};out=[]
for r in read('timing').itertuples():
    l,h=m[r.id];idx,t,pr=l[0][:3]
    assert set(l[1][0])==set(idx)-{r.A} and set(h[1][0])==set(idx)-{r.B}
    for j,old,p in zip(idx,t,pr):
        if j in (r.A,r.B):continue
        z=dict(id=r.id,uid=r.uid,mode=r.mode,kind=r.kind,main=r.main,exact=r.exact,wide=r.wide,position=j,old=old,p=p)
        for side,arm,pos,v in [('a',l,r.A,r.a_initial),('b',h,r.B,r.b_initial)]:
            k=arm[1][0].index(j)
            z.update({side+'_same':int(v==old),side+'_neighbor':int(abs(j-pos)==1),side+'_new':arm[1][1][k],side+'_change':int(arm[1][1][k]!=old),side+'_w':final(arm)[j]})
        out.append(z)
d=pd.DataFrame(out)
save(d,'third_positions.csv.gz')
tests=[]
for scope,w in [('primary',d[d.main==1]),('exact',d[d.main*d.exact==1]),('wide',d[d.wide==1])]:
    for k in ['Pure','Mixed']:
        for q in ['All','Q','K']:
            t=w[(w.kind==k)&((w['mode']==q)|(q=='All'))]
            for label,cond,choose_a in [
                    ('same_only_neighbor',(t.a_neighbor!=t.b_neighbor)&(t.a_same==t.a_neighbor)&(t.b_same==t.b_neighbor),t.a_neighbor),
                    ('neither_same',(t.a_neighbor!=t.b_neighbor)&(t.a_same+t.b_same==0),t.a_neighbor),
                    ('different_distance_any',t.a_same!=t.b_same,t.a_same)]:
                u=t[cond]
                for when in ['next','write']:
                    a,b=[u[s+'_change'] if when=='next' else u[s+'_w'].ne(u.old).astype(int) for s in 'ab']
                    x=a.where(choose_a==1,b);y=b.where(choose_a==1,a)
                    tests.append(dict(scope=scope,kind=k,mode=q,label=label,when=when,n=len(u),tasks=u.uid.nunique(),forks=u.id.nunique(),
                        x=x.sum(),y=y.sum(),first_only=(x>y).sum(),second_only=(y>x).sum(),effect=(x-y).mean(),p=exact(u.uid,x-y) if u.uid[x!=y].nunique()>=5 else np.nan))
v=adj(tests)
save(v,'third_tests.csv')
print(v.query("mode=='All' and label=='same_only_neighbor'").round(5).to_string(index=False))
z=read('same_fork');print('matched',len(z),z.uid.nunique(),exact(z.uid,z['diff']))
save([dict(n=len(z),tasks=z.uid.nunique(),positive=(z['diff']>0).sum(),negative=(z['diff']<0).sum(),p=exact(z.uid,z['diff']))],'matched.csv')

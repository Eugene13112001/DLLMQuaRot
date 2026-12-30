"""AUC with influence functions grouped by task, paired deltas, and decision tests."""
from fit import *
from scipy.stats import norm
def auc(y,s,labels):
    pos=s[y];neg=s[~y]
    if min(len(pos),len(neg))==0:return np.nan,None
    def pct(a,b):
        b=np.sort(b)
        return (np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/(2*len(b))
    up=pct(pos,neg);down=1-pct(neg,pos)
    a=up.mean()
    assert np.isclose(a,down.mean())
    vec=np.empty(len(s))
    vec[y]=(up-a)/len(pos);vec[~y]=(down-a)/len(neg)
    return a,np.bincount(labels,weights=vec)
def interval(m,z):
    if z is None or len(z)<2:return {}
    se=np.linalg.norm(z)*np.sqrt(len(z)/(len(z)-1))
    return dict(lo=m-1.96*se,hi=m+1.96*se,p=2*norm.sf(abs(m)/se) if se else np.nan)
def groups(x):
    for q in ['all','K','Q']:
        w=x if q=='all' else x[x['mode']==q]
        for kind in ['all','Pure','Mixed','Same']:
            g=w if kind=='all' else w[w.kind==kind]
            if len(g):yield q,kind,g
def panels(g,group):
    yield 'all',g
    if group=='answer':
        for name,flag in [('aligned',g.aligned),('exact',g.exact.eq(True)),('H124',g.primary),
                          ('H125',g.match125),('single',g.single.eq(1)),('unambiguous',g.aligned&g.consistent)]:
            yield name,g[flag]
    else:
        for name in ['math','code']:yield name,g[g.domain.eq(name)]
        if group=='runner':
            for name in ['H64','H82']:yield name,g[g.src.eq(name)]
        if group=='temporal':
            yield 'adjacent',g[g.lag==1]
        if group=='leader':
            yield 'no_previous',g[g.lag==0]
            yield 'previous',g[g.lag>0]
            yield 'above30',g[g.p>.30]
            for k in ['all','Pure','Mixed']:
                t=g if k=='all' else g[g.kind.eq(k)]
                n=t.groupby('uid')['mode'].nunique()
                yield 'matched_'+k,t[t.uid.isin(n[n==2].index)]
def paired(x,rng):
    a=x[x!=0]
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    if len(a)<=15:
        signs=1-2*((np.arange(2**len(a))[:,None]>>np.arange(len(a)))&1)
        p=np.mean(abs(signs@a)>=abs(a.sum())-1.e-10)
    else:
        p=(1+sum((np.abs((1-2*rng.integers(2,size=(2500,len(a))))@a)>=abs(a.sum())-1.e-10).sum() for _ in range(20)))/50001
    return dict(pp=x.mean()*100,lo=lo*100,hi=hi*100,p=p,nonzero=len(a))
def attach(group):
    g=tab(group)
    v=pd.read_csv(O/f'{group}_oof.csv.gz')
    names=pd.read_csv(O/f'{group}_models.csv').method.unique().tolist()
    if group=='answer':
        a=pd.read_csv(O/'links.csv.gz')
        g=g.merge(a,on='fid',validate='1:1')
    u=v.merge(g,on='sample uid mode kind fold y'.split(),validate='m:1')
    assert len(u)==len(g)*3
    if group=='answer':
        a=pd.read_csv(O/'extra.csv')
        u=u.merge(a,on=['sample','route'],validate='1:1')
        names+=['kernel','risk']
    if group=='temporal':
        extra=pd.read_csv(O/'previous.csv.gz')
        u=u.merge(extra,on=['key','n','pos','route'],validate='1:1')
        names+=['h125static','h125dynamic']
    return u,names
def main():
    rows=[];pol=[];tests=[]
    rng=np.random.default_rng(12607)
    for group in ['leader','temporal','answer','runner']:
        u,names=attach(group)
        isanswer=group=='answer'
        for route,b in u.groupby('route'):
            for sample,z in panels(b,group):
                for q,k,g in groups(z):
                    if sample.startswith('matched_') and sample!='matched_all' and not sample.endswith(k):continue
                    meta=dict(group=group,route=route,sample=sample,quant=q,kind=k,n=len(g),tasks=g.uid.nunique())
                    if isanswer:
                        for name in ['A','B']+names:
                            sel=np.repeat(name=='B',len(g)) if name in ['A','B'] else (g[name].to_numpy()>(.5 if name=='risk' else 0))
                            target=g.y.to_numpy()
                            change=target*sel
                            pol.append(dict(**meta,name=name,chosen=sel.sum(),gain=int((change==1).sum()),loss=int((change==-1).sum()),
                                right=int(g.goldA.sum()+change.sum()),vs_B=int(change.sum()-target.sum())))
                            if sample in ['aligned','all','H124'] and name in ['pair','full','kernel','risk'] and q=='all':
                                for ref,fl in [('A',0),('B',1),('history',g.history.gt(0).to_numpy(int))]:
                                    x=g.y*(sel.astype(int)-fl)
                                    tests.append(dict(**meta,name=name,ref=ref,**paired(x.groupby(g.uid).mean().to_numpy(),rng)))
                        g=g[g.y!=0]
                    y=g.y.to_numpy()==1
                    lab=pd.factorize(g.uid)[0]
                    scores={n:auc(y,g[n].to_numpy(),lab) for n in names}
                    if not isanswer:scores['confidence']=auc(y,-g.p.to_numpy(),lab)
                    for n,(a,i) in scores.items():
                        row=dict(**meta,name=n,used=len(y),positive=int(y.sum()),negative=int((~y).sum()),auc=a)
                        if i is not None:
                            row.update(interval(a,i))
                            for ref in ['history','confidence','full','h125dynamic']:
                                if ref in scores and ref!=n:
                                    delta=a-scores[ref][0]
                                    row['vs_'+ref]=delta
                                    row.update({s+'_'+ref:v for s,v in interval(delta,i-scores[ref][1]).items()})
                        rows.append(row)
        print(group,len(u),'predictions')
    x=pd.DataFrame(rows)
    def holm(d,z,col,out):
        r=d.loc[z].sort_values(col)
        d.loc[r.index,out]=np.minimum(1,np.maximum.accumulate(r[col].to_numpy()*np.arange(len(r),0,-1)))
    holm(x,(x.group=='leader')&(x.route=='cross')&(x['sample']=='all')&(x['quant']!='all')&(x.kind!='all')&(x.name=='full'),'p_history','holm_history')
    holm(x,(x.group=='leader')&(x.route=='cross')&(x['sample']=='all')&(x['quant']=='all')&(x.kind=='all')&x.name.isin(['L8','L17','L26','L35']),'p_history','holm_layer')
    t=pd.DataFrame(tests)
    holm(t,(t.route=='cross')&(t['sample']=='aligned')&(t.kind=='all')&t.name.isin(['pair','full','kernel'])&t.ref.isin(['A','B']),'p','holm')
    x.to_csv(O/'metrics.csv',index=False)
    t.to_csv(O/'decision_tests.csv',index=False)
    pd.DataFrame(pol).to_csv(O/'policies.csv',index=False)
    print(x.query("group=='leader' and route=='cross' and sample=='all' and name=='full'")[['quant','kind','n','positive','auc','lo','hi','vs_history','holm_history']].round(5).to_string(index=False))
if __name__=='__main__':main()

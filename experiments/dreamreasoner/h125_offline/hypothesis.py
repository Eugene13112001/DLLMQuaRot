"""Conditional associations, held-out re-use of revision scores, and answer decisions."""
from fit import *
from metrics import auc,groups,comparison
from scipy.stats import norm
rng=np.random.default_rng(12509)
# Contrast within mode / kind / 0.05 current confidence bins and elapsed-step bins.
# Fixed-effects least squares, task-cluster sandwich uncertainty.
def contrast(t,y,g,by):
    a=t.assign(_y=t[y].astype(float),_g=g.astype(float))
    z=a.groupby(by)[['_y','_g']].transform('mean')
    x=a._g-z._g
    e=a._y-z._y
    b=(x@e)/(x@x)
    u=(x*(e-b*x)).groupby(a.uid).sum()
    se=np.sqrt(u@u*len(u)/(len(u)-1))/(x@x)
    return dict(n=len(t),overlap=int((x!=0).sum()),tasks=len(u),pp=b*100,lo=(b-1.96*se)*100,hi=(b+1.96*se)*100,p=2*norm.sf(abs(b/se)))
def paired(z):
    x=z.to_numpy()
    a=x[x!=0]
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    if len(a)<=17:
        signs=1-2*((np.arange(2**len(a))[:,None]>>np.arange(len(a)))&1)
        p=np.mean(abs(signs@a)>=abs(a.sum())-1.e-10)
    else:
        hits=sum((np.abs((1-2*rng.integers(2,size=(2500,len(a))))@a)>=abs(a.sum())-1.e-10).sum() for _ in range(20))
        p=(hits+1)/50001
    return dict(pp=x.mean()*100,lo=lo*100,hi=hi*100,p=p,nonzero=len(a))
def main():
    t,a=load()
    l=t[t.role.eq('leader')].copy()
    l['conf_bin']=np.floor(l.p*20)
    l['elapsed']=np.digitize(l.lag,[2,3,5,9])
    l['anchor']=1
    rows=[]
    for sample,w in [('all',l),('adjacent',l[l.adjacent]),('stable',l[l.joint_high])]:
        for q,k,g in groups(w):
            if q!='all' and k!='all' or len(g)<60:continue
            base=['mode','conf_bin','elapsed']
            if k=='all':
                for adjust in [False,True]:
                    rows.append(dict(sample=sample,quant=q,kind=k,effect='Mixed-Pure',adjust=adjust,
                        **contrast(g,'revised',g.kind.eq('Mixed'),base if adjust else ['anchor'])))
            for layer in layers:
                h=g['drift'+str(layer)]
                for adjust in [False,True]:
                    rows.append(dict(sample=sample,quant=q,kind=k,effect='high-low'+str(layer),adjust=adjust,
                        **contrast(g,'revised',h>h.median(),base+['kind'] if adjust else ['anchor'])))
    rr=pd.DataFrame(rows)
    ix=rr.query("sample=='all' and quant=='all' and kind=='all' and adjust").sort_values('p')
    rr.loc[ix.index,'holm']=np.minimum(1,np.maximum.accumulate(ix.p.to_numpy()*np.arange(len(ix),0,-1)))
    rr.to_csv(O/'contrasts.csv',index=False)
    print(rr.loc[ix.index].round(5).to_string(index=False))
    scores=pd.read_csv(O/'predictions.csv.gz')
    a=a.reset_index(drop=True)
    by=[]
    for route,g in scores.query("group=='answer'").groupby('route'):
        z=a.merge(g[['point','fold','train','history','static','dynamic']],on='point',validate='1:1')
        for (f,src),b in z.groupby(['fold','train']):
            for tag in ['dynamic','static','history']:
                path=M/f'leader_revised_{src}_{f}_{tag}.npz'
                with np.load(path,allow_pickle=False) as dat:m=dict(dat)
                assert set(m['train_uid']).isdisjoint(b.uid)
                z.loc[b.index,'risk_'+tag]=infer(b,m)
        z['route']=route
        by.append(z)
    y=pd.concat(by,ignore_index=True)
    y.to_csv(O/'answer_predictions.csv',index=False)
    tests=[];risk=[]
    for route,x in y.groupby('route'):
        for q,k,g in groups(x):
            meta=dict(route=route,quant=q,kind=k,n=len(g),tasks=g.uid.nunique())
            sel=g.delta.ne(0)
            for tag in ['dynamic','static','history']:
                flag=g[tag]>0
                pred=g['risk_'+tag]
                risk.append(dict(**meta,model=tag,revised=g.delayedA.sum(),n_changed=sel.sum(),
                    auc_revision=auc(g.delayedA.eq(1).to_numpy(),pred.to_numpy()),
                    auc_sign=auc(g.delta[sel].eq(1).to_numpy(),pred[sel].to_numpy()),
                    gain_revised=((g.delta==1)&(g.delayedA==1)).sum(),harm_revised=((g.delta==-1)&(g.delayedA==1)).sum(),
                    gain_unchanged=((g.delta==1)&(g.delayedA==0)).sum(),harm_unchanged=((g.delta==-1)&(g.delayedA==0)).sum()))
                for ref,base in [('A',0),('B',1),('static',g.static.gt(0).astype(int))]:
                    dif=g.delta*(flag.astype(int)-base)
                    tests.append(dict(**meta,method=tag,vs=ref,net=int(dif.sum()),**paired(dif.groupby(g.uid).mean())))
    tests=pd.DataFrame(tests)
    tests.to_csv(O/'decision_tests.csv',index=False)
    risk=pd.DataFrame(risk)
    risk.to_csv(O/'risk.csv',index=False)
    print(tests.query("method=='dynamic' and route=='cross' and quant=='all' and kind=='all'").round(4).to_string(index=False))
    print(risk.query("model=='dynamic' and route=='cross' and quant=='all'").round(4).to_string(index=False))
if __name__=='__main__':main()

"""Evaluation only. No fitting or threshold selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

O=Path(__file__).resolve().parent
d=pd.read_csv(O/'pairs.csv.gz',low_memory=False)
pr=pd.read_csv(O/'predictions.csv.gz',low_memory=False)
v=pr.merge(d,on='id source uid fid mode kind'.split(),validate='m:1')
h=d[d.source.eq('historical')]
u=h.groupby('fid').agg(uid=('uid','first'),quant=('mode','first'),kind=('kind','first'),pairs=('id','size'),
                        graded=('delta','count'),distinct=('delta','nunique'),lo=('delta','min'),hi=('delta','max'))
u.to_csv(O/'duplicates.csv')
d.groupby(['source','mode','kind']).agg(n=('id','size'),graded=('delta','count'),tasks=('uid','nunique'),
    forks=('fid','nunique'),primary=('primary','sum'),hidden=('hh','sum')).to_csv(O/'inventory.csv')
assert len(u)==1588 and (u.hi-u.lo).max()==1
print('Repeats',u.distinct.value_counts().to_dict(), 'eligible repeats', (u.graded>1).sum())
rng=np.random.default_rng(12402)
def auc(y,x):
    n=y.sum()
    return ((rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))) if 0<n<len(y) else np.nan

def samples(x):
    for q in ['all','Q','K']:
        z=x if q=='all' else x[x['mode']==q]
        for k in ['all','Pure','Mixed']:
            g=z if k=='all' else z[z.kind==k]
            if len(g):yield q,k,g

def stats(t):
    x=t.to_numpy()
    a=x[x!=0]
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)
    lo,hi=np.percentile(boot,[2.5,97.5])
    if len(a)<=16:
        signs=1-2*((np.arange(2**len(a))[:,None]>>np.arange(len(a)))&1)
        p=np.mean(abs(signs@a)>=abs(a.sum())-1.e-10)
    else:
        hits=0
        for i in range(20):
            hits+=(abs((1-2*rng.integers(2,size=(2500,len(a)),dtype=np.int16))@a)>=abs(a.sum())-1.e-10).sum()
        p=(hits+1)/50001
    return dict(pp=x.mean()*100,lo=lo*100,hi=hi*100,p=p,nonzero=len(a))

def rank_ci(g):
    # Reweight the pairwise AUC numerator and denominator by bootstrap multiplicities of both UIDs.
    a=g[g.delta==1]
    b=g[g.delta==-1]
    if min(len(a),len(b))==0:return {}
    names=pd.Index(g.uid.unique())
    i,j=names.get_indexer(a.uid),names.get_indexer(b.uid)
    n=len(names)
    dif=a.score.to_numpy()[:,None]-b.score.to_numpy()
    win=(dif>0)+0.5*(dif==0)
    mat=np.zeros((n,n))
    np.add.at(mat,(i[:,None],j[None,:]),win)
    ma,mb=[np.bincount(k,minlength=n) for k in (i,j)]
    count=rng.multinomial(n,[1/n]*n,size=5000)
    den=(count@ma)*(count@mb)
    num=((count@mat)*count).sum(1)
    valid=den>0
    lo,hi=np.quantile(num[valid]/den[valid],[.025,.975])
    mixed=np.dot(ma,mb)
    return dict(auc_lo=lo,auc_hi=hi,valid_boot=valid.sum(),gain_tasks=(ma>0).sum(),loss_tasks=(mb>0).sum(),
                within_auc=mat.trace()/mixed if mixed else np.nan,within_pairs=mixed)
metrics=[]
tests=[]
policies=[]
tasks=[]
mechanism=[]
sets={}
p=v[v.source.eq('historical')&v.delta.notna()]
m=p[p.primary]
sets.update(primary=m,all_graded=p,exact=m[m.exact.eq(True)],BF_B=m[m.ref=='B'],clean=m[m.clean],
            strict=m[m.strict==1],single=m[m.single],exact_single=m[m.single&m.exact.eq(True)],
            available_hidden=m[m.hh],without_conflict=m[m.fid.isin(u[u.distinct==1].index)])
for name,sub in m.groupby('bench'):sets['bench_'+str(name)]=sub
for name in ['secondary','H94','H123A']:
    sets[name]=v[(v.source==name)&v.delta.notna()&(v.split!='held26')]
sets['held26']=v[v.split.eq('held26')]
sets['held26_BF_B']=sets['held26'].query("ref=='B'")
for label,s in sets.items():
    for (model,route),x in s.groupby(['method','route']):
        for q,k,g in samples(x):
            meta=dict(sample=label,method=model,route=route,quant=q,kind=k,n=len(g),tasks=g.uid.nunique())
            y=g.delta.to_numpy()
            z=g.score.to_numpy()
            flip=y!=0
            row=dict(**meta,A=int(g.goldA.sum()),B=int(g.goldB.sum()),gain=int((y==1).sum()),loss=int((y==-1).sum()),
                     auc_sign=auc(y[flip]==1,z[flip]),auc_gain=auc(y==1,g.p_gain.to_numpy()),
                     auc_harm=auc(y==-1,g.p_loss.to_numpy()),auc_change=auc(flip,1-g.p_tie.to_numpy()),
                     brier=np.mean((z-y)**2))
            if label in ['primary','held26','available_hidden'] and (model=='history' or q=='all'):
                row.update(rank_ci(g))
            metrics.append(row)
            choices={'positive':g.delay.to_numpy(),'top30_positive':g.select30.to_numpy()}
            if model=='history' and route=='joint':
                choices.update(A=np.zeros(len(y),bool),B=np.ones(len(y),bool),
                    BF_B=g.ref.eq('B').to_numpy(),low=g.top.le(.30).to_numpy(),oracle=y==1)
            for policy,sel in choices.items():
                hit=int((sel&(y==1)).sum())
                err=int((sel&(y==-1)).sum())
                info=dict(**meta,policy=policy,delayed=int(sel.sum()),fixed=hit,spoiled=err,net=hit-err,
                    missed=int((~sel&(y==1)).sum()),correct=int(g.goldA.sum()+hit-err),vs_B=int(hit-err-y.sum()),
                    vs_random=(hit-err)-sel.mean()*y.sum())
                policies.append(info)
                if label=='held26':
                    for effect in ['B-A','C-E','B-C','E-A']:
                        a,b=effect.split('-')
                        arms=g.rename(columns={'A':'posA','B':'posB','goldA':'A','goldB':'B'})
                        diff=(arms[a]-arms[b]).to_numpy()
                        mechanism.append(dict(**meta,policy=policy,effect=effect,all_net=int(diff.sum()),
                                              selected_net=int(diff[sel].sum()),other_net=int(diff[~sel].sum())))
                if model!='history' or policy!='positive' or label not in ['primary','held26','BF_B','exact','without_conflict']:continue
                t=pd.DataFrame(dict(uid=g.uid,vs_A=y*sel,vs_B=y*(sel-1),vs_low=y*(sel.astype(int)-(g.top<=.30).astype(int))))
                avg=t.groupby('uid')[['vs_A','vs_B','vs_low']].mean()
                for comp in avg:
                    family=('main' if label=='primary' and route=='cross' and q!='all' and k!='all' and comp!='vs_low' else
                         'pooled' if label=='primary' and q=='all' and k=='all' and comp!='vs_low' else 'exploratory')
                    tests.append(dict(**meta,comparison=comp,family=family,**stats(avg[comp])))
                tasks.extend([dict(**meta,**r) for r in avg.reset_index().to_dict('records')])
def save(a,name):
    x=pd.DataFrame(a)
    x.to_csv(O/(name+'.csv'),index=False,float_format='%.10g')
    return x
r=save(metrics,'metrics')
c=save(policies,'policies')
save(tasks,'task_effects')
save(mechanism,'forced_checks')
t=pd.DataFrame(tests)
for family in ['main','pooled']:
    x=t[t.family==family].sort_values('p')
    assert len(x)==(8 if family=='main' else 6)
    t.loc[x.index,'holm']=np.minimum(1,np.maximum.accumulate(x.p.to_numpy()*np.arange(len(x),0,-1)))
t.to_csv(O/'tests.csv',index=False)
print(r.query("sample=='primary' and method=='history' and route=='cross'")[['quant','kind','n','tasks','gain','loss','auc_sign','auc_lo','auc_hi','auc_change']].round(3).to_string(index=False))
print(c.query("sample in ['primary','held26'] and method=='history' and quant=='all' and kind=='all' and policy=='positive'").to_string(index=False))

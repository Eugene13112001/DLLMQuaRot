"""Disjoint intervals, no lagged outcome demeaning. Aggregate each history once per task."""
from pathlib import Path
import pandas as pd,numpy as np,os
from scipy.stats import t as student
os.chdir(Path(__file__).parent)
from regression import fit,cell,holm,save
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
a=a[a.primary.eq(1)&~a.src.isin(['H82','H94'])&~a.grade_conflict.eq(True)&~a.conditional.eq(True)].copy()
a['term']=a.native_terminal.fillna(0)>0
assert not a.duplicated(['uid','quant']).any()
g['check']=1
for col,labs in dict(pure=[2],only=[1],mixed=[3],order=[2,3],value=[1,3]).items():g[col]=g.label.isin(labs).astype(int)
ys=['pure','only','mixed','order','value']
def window(l,h):
 u=g[(g.block>=l)&(g.block+32<=h)].groupby('tag')[ys+['check']].sum()
 for y in ys:u[y]=u[y]/u.check
 return u
results=[];panels=[];rates=[];lag=[];pairdata=[]
for h in (1024,4096,8192,0):
 u=a[(a.length>=h) if h else a.complete.eq(1)].join(window(32,h or 25000),on='tag',how='inner')
 u['window']=h
 u['wrong']=1-u.native
 for y in ['fix','loss']:
    u[y]=((u.delta==(1 if y=='fix' else -1)).astype(float)).where((u.native==(0 if y=='fix' else 1))&u.delta.notna())
 panels.append(u)
 for sample,x in [('all',u),('no_terminal',u[~u.term])]:
    for q,r in x.groupby('quant'):
        for y in ['wrong','delta','fix','loss']:
            j=r[r[y].notna()].reset_index(drop=True)
            for k in ys:
                for level,v in j.groupby(y):
                    rates.append(dict(sample=sample,window=h,q=q,target=y,x=k,level=level,n=len(v),mean=v[k].mean()*100,med=v[k].median()*100))
            if len(j)<25 or j[y].value_counts().size<2 or j[y].ne(0).sum()<5 or j[y].eq(0).sum()<5:continue
            base=pd.get_dummies(j.bench,dtype=float)
            base['checks']=np.log1p(j.check)
            if not h:base['length']=np.log1p(j.length)
            for k in ys:
                X=np.column_stack([j[k]*10,base])
                if np.linalg.matrix_rank(X)<len(X.T):continue
                co,se,N=fit(X,j[[y]]*100,j.uid)
                results.append(dict(sample=sample,window=h,q=q,target=y,x=k,n=N,nonzero=j[y].ne(0).sum(),**cell(co[0,0],se[0,0],N)))
    both=x[x['quant']=='Q'].merge(x[x['quant']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
    if sample=='all':pairdata.append(both)
    for y in ['wrong','delta']:
        d=both.dropna(subset=[y+'_Q',y+'_K']).reset_index(drop=True)
        if len(d)<30:continue
        outcome=d[y+'_Q']-d[y+'_K']
        if outcome.ne(0).sum()<5:continue
        base=pd.get_dummies(d.bench,dtype=float)
        base['checks']=np.log1p(d.check_Q)-np.log1p(d.check_K)
        if not h:base['length']=np.log1p(d.length_Q)-np.log1p(d.length_K)
        for k in ys:
            X=np.column_stack([(d[k+'_Q']-d[k+'_K'])*10,base])
            co,se,N=fit(X,outcome.values[:,None]*100,d.uid)
            results.append(dict(sample=sample,window=h,q='Q-K',target=y,x=k,n=N,nonzero=outcome.ne(0).sum(),**cell(co[0,0],se[0,0],N)))
 if not h:continue
 # Prospective check. Early and future windows do not share positions.
 stop={1024:4096,4096:8192,8192:16384}[h]
 s=u[u.length>=stop].join(window(h,stop),on='tag',rsuffix='_next',how='inner')
 for q,r in s.groupby('quant'):
    j=r.reset_index(drop=True)
    if len(j)<25:continue
    for target in ['pure','mixed','value']:
        X=np.column_stack([j.pure*10,j.value*10,np.log1p(j.check),pd.get_dummies(j.bench,dtype=float)])
        co,se,N=fit(X,j[[target+'_next']]*100,j.uid)
        for i,k in enumerate(['pure','value']):
            lag.append(dict(q=q,history=h,until=stop,n=N,x=k,target=target,**cell(co[i,0],se[i,0],N)))
z=pd.DataFrame(results)
z['holm']=z.groupby('sample').p.transform(holm)
save(z,'answer_effects.csv')
save(rates,'by_answer.csv')
save(pd.concat(panels),'endpoints.csv.gz')
save(pd.concat(pairdata),'paired_endpoints.csv.gz')
l=pd.DataFrame(lag);l['holm']=holm(l.p);save(l,'forward_windows.csv')
print('Outcome tests',len(z),len(l))
print(z.query("sample=='all'").nsmallest(6,'p').round(5).to_string(index=False))
print(l[l.holm<.05].round(5).to_string(index=False)[:700])

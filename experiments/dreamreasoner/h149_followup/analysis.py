"""H149 supplement. All adjustment is retrospective; total length and rates are not exogenous."""
from pathlib import Path
import os,json,hashlib
import pandas as pd,numpy as np
from scipy.stats import fisher_exact,binomtest,t as student
from scipy.optimize import linear_sum_assignment
from regression import holm,cell,save
os.chdir(Path(__file__).parent)
for k,h in json.loads(Path('inputs.json').read_text()).items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h
a=pd.read_csv('events.csv').query("reason=='eligible'").copy()
g=pd.read_csv('history.csv.gz')
assert len(a)==594 and not a.duplicated(['quant','uid']).any()
a['band']=pd.cut(a.gates,[31,63,127,255,1e5],labels=['32-63','64-127','128-255','256+'])
a['len_band']=pd.cut(a.length,[0,2048,4096,8192,16384,50000],right=False,labels=['<2k','2k-4k','4k-8k','8k-16k','16k+'])
a['rate_band']=pd.cut(a.value_rate,[0,.025,.05,.075,.10,.15,.20,1.1],right=False)
a['freq']=1000*a.gates/a.length
S=20000
rng=np.random.default_rng(14951)
def gap(y,z):
 return 100*(np.mean(y[z==1])-np.mean(y[z==0]))
def simulate(y,prob):
 sim=[]
 for i in range(0,S,1000):
    v=rng.random((1000,len(y)))<prob
    nt=v.sum(1);hit=v@y
    sim.extend((hit/nt-(y.sum()-hit)/(len(y)-nt))*100)
 return np.array(sim)
def box(s):
 return dict(mean=np.mean(s),lo=np.quantile(s,.025),hi=np.quantile(s,.975))
def match(d,q,mode):
 # Maximum cardinality matching, minimum distance within calipers. Do not use answers.
 x=d[d.alarm==1];y=d[d.alarm==0]
 def pairs(k):return x[k].to_numpy()[:,None],y[k].to_numpy()[None,:]
 L=abs(np.log(pairs('length')[0]/pairs('length')[1]))
 N=abs(np.log(pairs('gates')[0]/pairs('gates')[1]))
 R=abs(pairs('value_rate')[0]-pairs('value_rate')[1])
 ok=(pairs('bench')[0]==pairs('bench')[1])&(L<=np.log(1.5))&(N<=np.log(1.5))
 dist=(L+N)/np.log(1.5)
 if mode=='rate':
    ok&=R<=.03
    dist+=R/.03
 i,j=linear_sum_assignment(np.where(ok,dist,1e6))
 good=ok[i,j];i=i[good];j=j[good]
 assert len(i)>0
 X=x.iloc[i];Y=y.iloc[j]
 z=pd.DataFrame(dict(q=q,mode=mode,bench=X.bench.values,alarm_id=X.uid.values,control_id=Y.uid.values,
    correct1=X.native.values,correct0=Y.native.values,len1=X.length.values,len0=Y.length.values,n1=X.gates.values,n0=Y.gates.values,rate1=X.value_rate.values,rate0=Y.value_rate.values))
 will=z.correct1-z.correct0
 return z,dict(q=q,mode=mode,pairs=len(z),right1=z.correct1.sum(),right0=z.correct0.sum(),gap=will.mean()*100,wins=will.gt(0).sum(),losses=will.lt(0).sum(),
    p=binomtest(int(will.gt(0).sum()),int(will.ne(0).sum())).pvalue if will.ne(0).any() else 1)
def reg(x,ctrl):
 y=x.native.values*100;hit=x.alarm.values
 X=np.column_stack([np.ones(len(x)),hit,ctrl])
 assert np.linalg.matrix_rank(X)==X.shape[1]
 L=np.linalg.pinv(X);h=(L.T*X).sum(1)
 assert h.max()<1-1e-8
 b=L@y;se=np.linalg.norm(L[1,:]*(y-X@b)/(1-h))
 return cell(b[1],se,len(y)-len(b)+1)
def split(x,keys):
 # Law of total covariance. Normalizer remains the observed alarm variance in every split.
 z=x.alarm.values;y=x.native.values
 center=x.groupby(keys,observed=True).alarm.transform('mean').values
 total=gap(y,z)
 within=100*((z-center)@y)/((z-z.mean())@(z-z.mean()))
 return dict(total=total,between=total-within,within=within,overlap=int(((center>0)&(center<1)).sum()))
bands=[];models=[];fixed=[];matchrows=[];matches=[];attribution=[];null=[];sims=[];short=[]
for q,x in a.groupby('quant'):
 y=x.native.values
 z=x.alarm.values
 for b,u in x.groupby('band',observed=True):
    tab=pd.crosstab(u.alarm,u.native).reindex(index=[0,1],columns=[0,1],fill_value=0)
    bands.append(dict(q=q,band=b,n=len(u),alarm=u.alarm.sum(),alarm_pct=100*u.alarm.mean(),correct=u.native.sum(),accuracy=100*u.native.mean(),
        length=u.length.median(),rate=100*u.value_rate.mean(),acc1=100*u[u.alarm==1].native.mean(),acc0=100*u[u.alarm==0].native.mean(),
        p=fisher_exact(tab).pvalue if u.alarm.nunique()==2 else np.nan))
 for lim in [32,48,64,96,128,192,256]:
    u=x[x.gates>=lim].copy()
    u['hit_at']=u.i.le(lim).astype(int)
    tab=pd.crosstab(u.hit_at,u.native).reindex(index=[0,1],columns=[0,1],fill_value=0)
    fixed.append(dict(q=q,limit=lim,n=len(u),n1=tab.loc[1].sum(),n0=tab.loc[0].sum(),correct1=tab.at[1,1],correct0=tab.at[0,1],acc1=u[u.hit_at==1].native.mean()*100,acc0=u[u.hit_at==0].native.mean()*100,
        p=fisher_exact(tab).pvalue if u.hit_at.nunique()==2 else np.nan))
 for m in ['exposure','rate']:
    ids,row=match(x,q,m);matches.append(ids);matchrows.append(row)
 for var in [['band'],['len_band'],['rate_band'],['bench'],['band','bench']]:
    attribution.append(dict(q=q,split='+'.join(var),**split(x,var)))
 for sample,d in [('all',x),('no_loop',x[~x.term]),('under128',x[x.gates<128])]:
    b=d.bench.where(d.bench.map(d.bench.value_counts())>=5,d.bench.value_counts().index[0])
    bench=pd.get_dummies(b,drop_first=True,dtype=float)
    length=np.log(d.length);n=np.log(d.gates);r=d.value_rate
    for name,C in [('raw',[]),('length',[length,length**2]),('gates',[n,n**2]),('tasks_length_gates',[bench,length,length**2,n,n**2]),('plus_rate',[bench,length,length**2,n,n**2,r,r**2]),('shuffle_propensity',[d.null_alarm])]:
        mat=np.column_stack(C) if C else np.empty((len(d),0))
        models.append(dict(q=q,sample=sample,adjustment=name,n=len(d),**reg(d,mat)))
 # Same Bernoulli value-mismatch rate for every check of the quantizer.
 # The only assignment difference across tasks in this artificial null is number of checks.
 p=np.average(x.value_rate,weights=x.gates)
 H=100000;N=x.gates.max()
 hist=np.zeros(N+1)
 for start in range(0,H,2000):
    seq=rng.random((2000,N))<p
    cs=np.empty((2000,N+1),np.int16);cs[:,0]=0
    np.cumsum(seq,axis=1,out=cs[:,1:])
    alert=cs[:,32:]-2*cs[:,16:-16]+cs[:,:-32]>=3
    ts=32+alert.argmax(axis=1)
    hist+=np.bincount(ts[alert.any(axis=1)],minlength=N+1)
 prob=np.cumsum(hist)/H
 for n in [32,64,96,128,192,256,384,512]:
    short.append(dict(q=q,checks=n,p=p,probability=prob[n]))
 for sim_name,pr in [('same_rate',prob[x.gates]),('own_count',x.null_alarm.values)]:
    v=simulate(y,pr)
    null.append(dict(q=q,model=sim_name,common_p=p if sim_name=='same_rate' else np.nan,alarms_expected=pr.sum(),observed=gap(y,z),**box(v)))
    sims.append(pd.DataFrame(dict(q=q,model=sim_name,gap=v)))
for data,k in [(models,'adjusted'),(matchrows,'matching'),(bands,'bands'),(fixed,'fixed')]:
 df=pd.DataFrame(data);df.loc[df.p.notna(),'holm']=holm(df.p.dropna());save(df,k+'.csv')
save(attribution,'split.csv');save(null,'counterfactual.csv');save(pd.concat(sims),'draws.csv.gz')
save(pd.concat(matches),'matches.csv');save(short,'exposure.csv')
print(pd.DataFrame(null).round(3).to_string(index=False))
print(pd.DataFrame(models).query("sample=='all'")[['q','adjustment','beta','lo','hi','p']].round(3).to_string(index=False))
print(pd.DataFrame(matchrows).round(3).to_string(index=False))
print(pd.DataFrame(attribution).round(2).to_string(index=False))

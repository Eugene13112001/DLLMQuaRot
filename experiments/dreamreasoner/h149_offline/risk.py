"""First occurrence risk sets, common-prefix landmarks and task-clustered inference."""
import numpy as np,pandas as pd,os,json
from pathlib import Path
from scipy.stats import t as student, fisher_exact,ttest_1samp
from regression import save,cell,holm
os.chdir(Path(__file__).parent)
cfg=json.loads(Path('protocol.json').read_text())
rng=np.random.default_rng(cfg['seed']+1)
a=pd.read_csv('events.csv')
a=a[a.use].copy()
g=pd.read_csv('history.csv.gz').merge(a[['tag','uid','bench','quant','length','native','term','alarm','depth','gates','i']].rename(columns={'depth':'onset','i':'onset_i'}),on='tag',validate='m:1')
g['log_depth']=np.log1p(g.depth)
g['log_len']=np.log1p(g.length)
g['log_n']=np.log1p(g.i)
assert g.groupby('tag').i.diff().dropna().eq(1).all()
def design(d,ctrl):
 if ctrl is None:return np.empty((len(d),0))
 return np.column_stack([d[ctrl].values,pd.get_dummies(d.bench,drop_first=True,dtype=float)])
def reg(d,ctrl):
 # Exact gate index intercepts, eliminating stratum means before regression.
 X=design(d,ctrl)
 M=np.column_stack([d['hit'],X,d.native*100])
 M-=pd.DataFrame(M).groupby(d.stratum.values).transform('mean').to_numpy()
 f,X,y=M[:,0],M[:,1:-1],M[:,-1]
 L=np.linalg.pinv(X);u=f-X@(L@f);v=y-X@(L@y)
 assert u@u>1e-8
 beta=u@v/(u@u)
 # Sandwich influence for the focal coefficient; all entries from a task are kept together.
 psi=pd.Series(u*(v-beta*u)/(u@u),index=d.uid).groupby(level=0).sum()
 se=np.linalg.norm(psi)*np.sqrt(len(psi)/(len(psi)-1))
 r=cell(beta,se,len(psi))
 return r,psi
def riskset(s):
 n=s.groupby('stratum').hit.agg(['size','sum'])
 use=n[(n['sum']>0)&((n['size']-n['sum'])>=5)].index
 return s[s.stratum.isin(use)].copy()
def summary(d):
 h=d[d.hit.eq(1)]
 return dict(n=d.uid.nunique(),steps=d.stratum.nunique(),alarms=len(h),comparisons=len(d)-len(h),correct=int(h.native.sum()))
def paired_fit(d,name,spec,ctrl,category):
 inf={};est={}
 for q in ['Q','K']:
    use=riskset(d[d['quant']==q])
    if use.hit.sum()<5 or use.uid.nunique()<15:continue
    r,psi=reg(use,ctrl)
    y=dict(family=category,window=name,spec=spec,q=q,**summary(use),**r)
    if category=='main' and spec=='adjusted':
        # Cluster multiplier sensitivity, one Rademacher weight per independent task.
        B=cfg['wild']
        w=psi.values
        T=(rng.integers(0,2,(B,len(w)),dtype=np.int8)*2-1)@w
        y['multiplier']=(1+(abs(T)>=abs(r['beta'])).sum())/(1+B)
        psi.to_frame('influence').to_csv('influence_'+q+'.csv')
        save(use[['uid','tag','bench','i','hit','depth','native','prior16','rate','length']],'risk_'+q+'.csv.gz')
    inf[q]=psi;est[q]=r['beta'];out.append(y)
 if len(inf)==2:
    delta=inf['Q'].subtract(inf['K'],fill_value=0)
    se=np.linalg.norm(delta)*np.sqrt(len(delta)/(len(delta)-1))
    out.append(dict(family=category,window=name,spec=spec,q='Q-K',n=len(delta),**cell(est['Q']-est['K'],se,len(delta))))
def first(w,k):
 x=g[g.i.ge(2*w)].copy()
 x['hit']=x['jump'+str(w)].ge(k).astype(int)
 x=x[(x.groupby('tag').hit.cumsum()-x.hit).eq(0)].copy()
 x['stratum']=x.i
 assert x.groupby('tag').hit.sum().max()<=1
 return x
out=[]
s=first(16,3)
assert set(s[s.hit.eq(1)].tag)==set(a[a.alarm.eq(1)].tag)
main=['log_depth','prior16','rate']
for spec,ctrl in [('step_only',None),('prior',['log_depth','prior16']),('adjusted',main),('length',main+['log_len'])]:
 paired_fit(s,'16x3',spec,ctrl,'main')
for name,v in [('no_loop',s[~s.term]),('before_last_block',s[s.block+32<s.length]),('no_math',s[s.bench!='math'])]:
 paired_fit(v,name,'adjusted',main,'sensitivity')
# Persistence can only be recognized 16 gates later. At the confirmation step
# compare confirmed events with all continuations without a confirmed event yet.
v=g[g.i.ge(48)].copy()
v['then']=g.groupby('tag').jump16.shift(16).reindex(v.index)
v['base16']=g.groupby('tag').prev16.shift(16).reindex(v.index)
v['past']=g.groupby('tag').prior16.shift(16).reindex(v.index)
v['hit']=(v['then'].ge(3)&(v.cur16-v.base16).ge(3)).astype(int)
v=v[(v.groupby('tag').hit.cumsum()-v.hit).eq(0)].copy()
v['stratum']=v.i
paired_fit(v,'confirmed16','adjusted',['log_depth','past','rate'],'sensitivity')
common=a[a.reason.eq('eligible')].groupby('uid').size()
paired_fit(s[s.uid.isin(common[common==2].index)],'common_tasks','adjusted',main,'sensitivity')
for w,k in cfg['alternative_windows']:
 v=first(w,k)
 paired_fit(v,str(w)+'x'+str(k),'adjusted',['log_depth','prior'+str(w),'rate'],'sensitivity')
# Independent time scale: fixed nonoverlapping bins of 1024 generated positions.
tt=g.assign(bin=(g.depth//1024).astype(int))
tt=tt.groupby(['tag','bin']).agg(values=('value','sum'),checks=('value','size')).reset_index()
tt['frequency']=tt['values']/tt.checks
tt['prev_bin']=tt.groupby('tag').bin.shift(1)
tt['prev_rate']=tt.groupby('tag').frequency.shift(1)
tt['prev_n']=tt.groupby('tag').checks.shift(1)
tt['rate']=tt.groupby('tag')['values'].cumsum()/tt.groupby('tag').checks.cumsum()
tt=tt.merge(a[['tag','uid','bench','quant','native','length']],on='tag',validate='m:1')
tt['stratum']=1024*(tt.bin+1)
tt=tt[(tt.stratum<=tt.length)&(tt.bin-tt.prev_bin==1)&(tt.prev_n>=10)&(tt.checks>=10)].copy()
tt['hit']=(tt.frequency-tt.prev_rate>=.15-1e-10).astype(int)
tt['log_n']=np.log1p(tt.checks)
tt['log_prev']=np.log1p(tt.prev_n)
tt=tt[(tt.groupby('tag').hit.cumsum()-tt.hit).eq(0)]
save(tt,'token_windows.csv.gz')
paired_fit(tt,'1024tokens','adjusted',['log_n','log_prev','rate'],'sensitivity')
# Compare among trajectories reaching the same fixed generation depth, before that depth only.
marks=[];exact=[]
for depth in cfg['landmarks']:
 x=g[(g.length>=depth)&(g.depth<depth)&g.i.ge(32)].drop_duplicates('tag',keep='last').copy()
 x['hit']=x.onset.lt(depth).astype(int)
 x['stratum']=1
 marks.append(x[['tag','uid','quant','bench','native','length','hit','i','rate']].assign(horizon=depth))
 for q,j in x.groupby('quant'):
    cross=pd.crosstab(j.hit,j.native).reindex(index=[0,1],columns=[0,1],fill_value=0)
    exact.append(dict(q=q,horizon=depth,alarm=len(j[j.hit.eq(1)]),correct_alarm=int(cross.at[1,1]),control=len(j[j.hit.eq(0)]),correct_control=int(cross.at[0,1]),fisher=fisher_exact(cross).pvalue))
 paired_fit(x,str(depth),'adjusted',['log_n','rate'],'landmark')
e=pd.DataFrame(exact);e['holm10']=holm(e.fisher);save(e,'milestones.csv')
save(pd.concat(marks),'landmarks.csv')
# Separate searches for a specific risky phase; compare only within the same depth band and gate count.
for lo,hi in [(0,1024),(1024,2048),(2048,4096),(4096,8192),(8192,24577)]:
 sub=s[s.depth.between(lo,hi-1)]
 paired_fit(sub,f'{lo}-{hi}','adjusted',main,'phase')
v=pd.DataFrame(out)
v['family_holm']=v.groupby(['family','spec']).p.transform(holm)
v['overall_holm']=holm(v.p)
save(v,'associations.csv')
print(v.query('family=="main"')[['spec','q','n','alarms','beta','lo','hi','p','family_holm']].round(4).to_string(index=False))
print(v.query('family!="main"').nsmallest(4,'p')[['family','window','q','spec','beta','p','family_holm']].to_string(index=False))
# Retrospective alarm anywhere. This is intentionally not the primary inference.
naive=[];timing=[];null=[]
for q,x in a[a.reason.eq('eligible')].groupby('quant'):
 t=pd.crosstab(x.alarm,x.native)
 for hit,h in x.groupby('alarm'):
    naive.append(dict(q=q,hit=hit,n=len(h),correct=int(h.native.sum()),accuracy=100*h.native.mean(),length=h.length.median(),gates=h.gates.median(),value_pct=100*h.value_rate.mean(),p=fisher_exact(t).pvalue))
 h=x[x.alarm==1]
 timing.append(dict(q=q,n=len(h),p25=h.depth.quantile(.25),median=h.depth.median(),p75=h.depth.quantile(.75),median_i=h.i.median(),span=h.span16.median(),first_check=h.i.eq(32).sum()))
 # Convolve the individual Bernoulli distributions for number of ever-alarms.
 mass=np.array([1.])
 for pr in x.null_alarm:mass=np.convolve(mass,[1-pr,pr])
 lo,hi=np.searchsorted(np.cumsum(mass),[.025,.975])
 pv=min(1.,2*min(mass[:len(h)+1].sum(),mass[len(h):].sum()))
 null.append(dict(q=q,n=len(x),observed=len(h),expected=x.null_alarm.sum(),lo=lo,hi=hi,p=pv,nominal=(x.scan_p<.05).sum(),bh=(x.scan_bh<.05).sum()))
save(naive,'naive.csv');save(timing,'timing.csv')
r=pd.DataFrame(null);r['holm']=holm(r.p);save(r,'shuffle.csv')
print(pd.DataFrame(naive).round(4).to_string(index=False))
print(r.to_string(index=False))

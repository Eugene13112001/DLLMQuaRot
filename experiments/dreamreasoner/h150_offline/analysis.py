"""H150. Risk set at the first event and at the next nonoverlapping check window."""
from pathlib import Path
import pandas as pd,numpy as np,os,json
from regression import save,cell,holm
from scipy.stats import betabinom,fisher_exact
os.chdir(Path(__file__).parent)
a=pd.read_csv('inventory.csv')
r=pd.read_csv('windows.csv.gz').sort_values(['tag','i'])
base=r.merge(a[['tag','uid','bench','quant','grade','role','platform','native','term','complete']],on='tag',validate='m:1')
base['loglength']=np.log1p(base.length)
base['logspan']=np.log1p(base.span)
base['marker']=0
def annotate(w,cut):
 x=w.copy()
 x['hit']=x['tail'].le(cut)&x.excess.gt(0)
 x['risk']=x.groupby('tag').hit.cumsum()-x.hit.astype(int)==0
 x['event']=x.hit&x.risk
 first=x[x.event].set_index('tag')
 for col in ['i','depth','mu','excess','count16','obs','past']:
    x['init_'+col]=x.tag.map(first[col])
 x['age']=(x.i-x.init_i)/16
 x['persist']=x.obs.gt(x.init_mu)
 x['strict']=betabinom.sf(x.count16-1,16,x.init_past+.5,x.init_i-16-x.init_past+.5)<=cut
 x['ended']=((x.age>0)&~x.persist).groupby(x.tag).cumsum().gt(0)
 x['duration']=np.where(x.age.ge(0)&~x.ended,1+x.age,0).astype(int)
 return x
x=annotate(base,.10)
save(x,'panel.csv.gz')
f=x[x.event].set_index('tag')
u=x[x.age==1].set_index('tag')
v=a.copy()
v['ever']=v.tag.isin(f.index)
for col in ['i','depth','mu','obs','excess','span','block']:
 v['first_'+col]=v.tag.map(f[col])
for col in ['obs','persist','strict','depth']:
 v['next_'+col]=v.tag.map(u[col])
v['run_windows']=v.tag.map(x.groupby('tag').duration.max()).fillna(0).astype(int)
v['run_stop']=v.tag.map(x[x.duration.gt(0)].groupby('tag').depth.max())
v['censored']=v.ever&(v.first_i+(v.run_windows-1)*16==v.gates//16*16)
v['run_span']=v.run_stop-v.first_depth+v.first_span
save(v,'per_trace.csv')
ar=v[v.grade&v.windows.gt(0)].copy()
ar['condition']=np.select([~ar.ever,ar.next_obs.isna(),ar.next_obs.gt(ar.first_mu)],['none','censored_at_onset','persistent'],'transient')
save(ar.groupby(['quant','condition']).agg(n=('tag','size'),correct=('native','sum'),accuracy=('native','mean'),median_length=('length','median'),median_checks=('gates','median'),depth=('first_depth','median'),span=('first_span','median')).reset_index(),'descriptive.csv')
out=[];skips=[];influences=[];raw=[]
main=['native','rev','cue','repeat']
metrics=main+['write','speed','pivot','lexical','numbers']
def model(sub,label,target,adjusted='main',exposure=None):
 y=target if target in ['native','lexical','numbers'] else 'd_'+target
 d=sub[sub[y].notna()].copy()
 if target!='native':d=d[d.has_text]
 if not len(d):return
 if exposure is None:exposure='event' if label=='onset' else 'persist'
 d['positive']=d[exposure].astype(int)
 # Exact gate ordinal for onset. Among alerted cases compare continued vs resolved
 # with a smooth log of ordinal because few matched pairs reach identical ages.
 if label=='onset':
    tab=d.groupby('i').positive.agg(['sum','size'])
    idx=tab.index[(tab['sum']>0)&(tab['size']-tab['sum']>=5)]
    d=d[d.i.isin(idx)].copy()
 pos=d.positive.sum();neg=len(d)-pos
 q=sub['quant'].iloc[0]
 key=dict(q=q,stage=label,target=target,model=adjusted,exposure=exposure)
 if min(pos,neg)<5 or len(d)<21 or d[y].nunique()<2:
    skips.append(dict(**key,pos=pos,neg=neg));return
 cols=['logdepth','mu'] if label=='onset' else ['logdepth','init_mu','init_excess']
 if label!='onset':
    d['logstep']=np.log(d.i);cols.append('logstep')
 if adjusted=='length':cols+=['loglength']
 if adjusted=='cumulative':cols+=['rate']
 if adjusted=='span':cols+=['logspan']
 if adjusted=='prior_text' and target!='native':cols+=['before_'+target]
 if adjusted=='raw':mat=np.empty((len(d),0))
 else:
    ds=d.bench.where(d.bench.map(d.bench.value_counts())>=5,d.bench.value_counts().index[0])
    mat=np.column_stack([d[cols].values,pd.get_dummies(ds,drop_first=True,dtype=float)])
 M=np.column_stack([d.positive,mat,d[y]*100])
 if label=='onset':M-=pd.DataFrame(M).groupby(d.i.values).transform('mean').to_numpy()
 else:M-=M.mean(0)
 z,X,Y=M[:,0],M[:,1:-1],M[:,-1];pinv=np.linalg.pinv(X)
 F=z-X@(pinv@z);Y0=Y-X@(pinv@Y)
 assert F@F>1e-8
 beta=F@Y0/(F@F)
 psi=pd.Series(F*(Y0-F*beta)/(F@F),index=d.uid).groupby(level=0).sum()
 se=np.linalg.norm(psi)*np.sqrt(len(psi)/(len(psi)-1))
 estimate=cell(beta,se,len(psi))
 if se<1e-9:skips.append(dict(**key,pos=pos,neg=neg));return
 if adjusted=='main':
    for uid,val in psi.items():influences.append(dict(**key,uid=uid,psi=val))
    for k,j in d.groupby('positive'):
        raw.append(dict(**key,flag=k,n=len(j),tasks=j.uid.nunique(),before=100*j['before_'+target].mean() if target not in ['native','lexical','numbers'] else np.nan,
            after=100*j['after_'+target].mean() if target not in ['native','lexical','numbers'] else np.nan,avg=100*j[y].mean()))
 out.append(dict(**key,tasks=len(psi),pos=pos,neg=neg,**estimate))
def run(w,variant,targets):
 for q,t in w.groupby('quant'):
    for y in targets:
        model(t[t.risk],'onset',y,variant)
        model(t[t.age.eq(1)],'duration',y,variant)
q=x[x.grade]
run(q,'main',metrics)
for variant in ['raw','length','span','cumulative','prior_text']:
 run(q,variant,main if variant!='prior_text' else main[1:])
run(q[~q.term],'no_loop',main)
run(q[q.span<=1024],'nearby',main)
run(q[q.bench!='math'],'nonmath',main)
run(q[q.role.eq('native')&q.uid.isin(ar.groupby('uid').size().loc[lambda t:t.eq(2)].index)],'common',main)
for cut in [.05,.20]:
 run(annotate(base[base.grade],cut),'threshold_'+str(cut),main)
for mode,w in [('ungraded_included',x[x.role=='native']),('train_PPU',x[(x.role=='training')&(x.platform=='PPU')]),('train_H200',x[(x.role=='training')&(x.platform=='H200')])]:
 run(w,mode,main[1:])
for k,t in q.groupby('quant'):
 for y in main:model(t[t.age.eq(1)],'duration',y,'repeat_tail','strict')
 # Sensitivity: two versus three consecutive elevated windows; classification only at confirmation.
 t=t.copy()
 t['was_up']=t.groupby('tag').persist.shift().eq(True)
 for y in main:model(t[t.age.eq(2)&t.was_up],'duration',y,'third_window','persist')
z=pd.DataFrame(out)
z['family']=np.where(z.model.eq('main'),np.where(z.target.isin(main),'primary16','secondary'),'sensitivity_'+z.model)
z['holm']=z.groupby('family').p.transform(holm)
z['holm_all']=holm(z.p)
save(z,'effects.csv')
save(pd.DataFrame(skips),'skipped.csv')
save(pd.DataFrame(raw),'averages.csv')
inf=pd.DataFrame(influences);save(inf,'influences.csv.gz')
cross=[]
for (stage,target),d in inf.groupby(['stage','target']):
 if d.q.nunique()<2:continue
 m=d.pivot(index='uid',columns='q',values='psi').fillna(0)
 e=z[(z.model=='main')&z.stage.eq(stage)&z.target.eq(target)].set_index('q')
 D=m.Q-m.K
 cross.append(dict(stage=stage,target=target,n=len(m),**cell(e.at['Q','beta']-e.at['K','beta'],np.linalg.norm(D)*np.sqrt(len(m)/(len(m)-1)),len(m))))
cc=pd.DataFrame(cross);cc['holm']=holm(cc.p);save(cc,'contrast.csv')
print(z.query('family=="primary16"')[['q','stage','target','tasks','pos','neg','beta','lo','hi','p','holm']].round(4).to_string(index=False))
print('Skipped',len(skips),'Lowest adjusted p (all)',z.holm_all.min())
print(pd.read_csv('descriptive.csv').round(3).to_string(index=False))

"""H147. Conditional discrepancies and final answer, with native history only."""
import os,sys,hashlib,json,platform
from pathlib import Path
import pandas as pd,numpy as np,scipy
from scipy.stats import t as student
os.chdir(Path(__file__).parent)
from regression import fit,cell,holm,save
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
b=pd.read_csv('blocks.csv.gz')
assert a.tag.is_unique and not g.duplicated(['tag','n']).any() and not b.duplicated(['tag','block']).any()
assert (g.label.isin([0,1,2,3])).all() and (b.groupby('tag').block.diff().dropna()==32).all()
assert (g.groupby('tag').size().reindex(a.tag,fill_value=0).values==a.gates.values).all()
a['use']=a.primary.eq(1)&~a.src.isin(['H82','H94'])
a['ok']=a.use&~a.grade_conflict.eq(True)&~a.conditional.eq(True)
a['term']=a.native_terminal.fillna(0)>0
assert not a[a.use].duplicated(['uid','quant']).any()
assert (a.loc[a.delta.notna(),'h17']-a.loc[a.delta.notna(),'native']==a.loc[a.delta.notna(),'delta']).all()
save(a.groupby(['primary','training','use','ok','bench','quant','platform','complete']).agg(traces=('tag','size'),gates=('gates','sum'),native=('native','count'),graded=('delta','count')).reset_index(),'coverage.csv')
g['check']=1
for col,labs in dict(pure=[2],only=[1],mixed=[3],order=[2,3],value=[1,3]).items():g[col]=g.label.isin(labs).astype(int)
ys=['pure','only','mixed','order','value']
assert (g.order==g.pure+g.mixed).all() and (g.value==g.only+g.mixed).all()
g['depth']=g.block+32-g.hidden
assert g.groupby('tag').depth.diff().dropna().gt(0).all()
meta=['tag','uid','quant','bench','use','ok','term','training','platform','complete','length','native','delta']
ag=g.groupby(['tag','block'])[['check']+ys].sum().reset_index()
b=b.merge(ag,on=['tag','block'],how='left',validate='1:1').fillna(0)
assert b.check.sum()==len(g)
# All preceding blocks completed before this one.
cols=['check','pure','value','changes','opportunities','passes','tokens','unc']
c=b.groupby('tag')[cols].cumsum()-b[cols]
def lag(n):return c.groupby(b.tag).shift(n,fill_value=0)
hist=pd.DataFrame(index=b.index)
for prefix,z in [('near',c-lag(4)),('far',lag(4)-lag(64)),('old',lag(64))]:
 for metric,num,den in [('pure','pure','check'),('value','value','check'),('rev','changes','opportunities'),('unc','unc','passes'),('speed','passes','tokens')]:
    hist[prefix+'_'+metric]=z[num]/z[den].replace(0,np.nan)
 hist[prefix+'_n']=z.check
 hist[prefix+'_tokens']=z.tokens
hist[['tag','block']]=b[['tag','block']]
p=g.merge(hist,on=['tag','block'],validate='m:1').merge(a[meta],on='tag',validate='m:1')
assert len(p)==len(g)
for pre in ['near','far','old']:
 assert p[pre+'_rev'].dropna().between(0,1).all()
assert ((p.near_tokens+p.far_tokens+p.old_tokens)==p.block).all()
save(p[['tag','n','block','depth','label']+[k for k in hist.columns if k not in ['block','tag']]],'prior.csv.gz')
s=p[p.use].copy()
s['band']=pd.cut(s.block,[0,1024,4096,8192,16384,100000],right=False,labels=['0-1k','1-4k','4-8k','8-16k','16k+'])
by=s.groupby(['tag','quant','band'],observed=True)[ys+['check']].sum().reset_index()
for y in ys:by[y+'_pct']=100*by[y]/by.check
save(by,'trajectory_bands.csv')
save(by.groupby(['quant','band'],observed=True).agg(n=('tag','size'),checks=('check','sum'),**{y:(y+'_pct','mean') for y in ys}).reset_index(),'depth.csv')
def desc(sample):
 z=sample.groupby(['tag','uid','quant','band'],observed=True)[ys].mean().reset_index()
 out=[]
 for hi in ['1-4k','4-8k','8-16k','16k+']:
    w=z[z.band.isin(['0-1k',hi])]
    ids=w.groupby('uid').size();ids=ids[ids==4].index
    w=w[w.uid.isin(ids)]
    if len(ids)<5:continue
    for y in ys:
        values=w.pivot(index='uid',columns=['quant','band'],values=y)*100
        for quant in ('Q','K','Q-K'):
            def get(band):
                if quant=='Q-K':return values['Q',band]-values['K',band]
                return values[quant,band]
            u,v=get('0-1k'),get(hi)
            d=v-u;n=len(d);se=d.std()/np.sqrt(n);t=student.ppf(.975,n-1)
            out.append(dict(quant=quant,window=hi,metric=y,n=n,early=u.mean(),late=v.mean(),diff=d.mean(),lo=d.mean()-t*se,hi=d.mean()+t*se,p=2*student.sf(abs(d.mean())/se,n-1) if se else 1))
 return pd.DataFrame(out)
tables=[]
for name,sub in [('primary',s),('no_terminal',s[~s.term])]:
    z=desc(sub);z['sample']=name
    z['holm']=holm(z.p);tables.append(z)
z=pd.concat(tables)
save(z,'paired_depth.csv')
print(z.query("sample=='primary' and window=='4-8k'")[['quant','metric','n','early','late','diff','holm']].round(4).to_string(index=False),flush=True)
effects=[]
ids=s.groupby('uid')['quant'].nunique()
for name,sub in [('native',s),('common',s[s.uid.isin(ids[ids==2].index)]),('no_terminal',s[~s.term]),('equal_trace',s),('train_PPU',p[p.training&p.platform.eq('PPU')]),('train_H200',p[p.training&p.platform.eq('H200')])]:
 for q,x in sub.groupby('quant'):
    x=x[x.groupby('tag').tag.transform('size')>1].reset_index(drop=True)
    assert x.tag.nunique()==x.uid.nunique()
    # Disjoint windows. Model includes absence/count of BF comparisons and local state.
    controls=pd.DataFrame(dict(logdepth=np.log2(x.depth),gap=x.gap*100,top=x.top,top2=x.top**2,step=x.step,hidden=x.hidden,hidden2=x.hidden**2))
    controls=pd.concat([controls,pd.get_dummies(x.depth//512,prefix='depth',drop_first=True,dtype=float)],axis=1)
    focal={}
    for pre in ['near','far','old']:
        n=x[pre+'_n']
        controls[pre+'_none']=n.eq(0).astype(float)
        controls[pre+'_count']=np.log1p(n)
        controls[pre+'_empty']=x[pre+'_tokens'].eq(0).astype(float)
        for k in ['rev','unc','speed','pure','value']:
            col=pre+'_'+k
            focal[col]=x[col].fillna(0)*10
    X=pd.concat([pd.DataFrame(focal),controls],axis=1)
    weights=1/x.groupby('tag').tag.transform('size') if name=='equal_trace' else None
    if name=='native':
        # Diagnostic only. Demeaning lagged outcomes creates mechanical negative correlations.
        cf,sf,nf=fit(X,x[ys]*100,x.tag,True)
        for i,k in enumerate(focal):
            for j,y in enumerate(ys):
                effects.append(dict(sample='demeaned_diagnostic',quant=q,x=k,y=y,tasks=nf,checks=len(x),**cell(cf[i,j],sf[i,j],nf)))
    X=pd.concat([X,pd.get_dummies(x.bench,prefix='bench',dtype=float)],axis=1)
    co,se,N=fit(X,x[ys]*100,x.tag,False,weights)
    for i,k in enumerate(focal):
        for j,y in enumerate(ys):
            effects.append(dict(sample=name,quant=q,x=k,y=y,tasks=N,checks=len(x),**cell(co[i,j],se[i,j],N)))
eff=pd.DataFrame(effects)
eff['holm']=eff.groupby('sample').p.transform(holm)
save(eff,'history_effects.csv')
print('History done',flush=True)

from pathlib import Path
import numpy as np,pandas as pd,os
from scipy.stats import binomtest
os.chdir(Path(__file__).parent)
a=pd.read_csv('located.csv')
p=pd.read_csv('pairs.csv').merge(a[['tag','stage','uid']],on='tag',validate='1:1')
g=pd.read_csv('../h150_offline/checks.csv.gz')
rng=np.random.default_rng(1510)
results=[]
for (stage,q),s in p.groupby(['stage','q']):
 for area in ['prior','last8']:
    for col in ['v','pure','mixed','rev']:
        def get(prefix):
            label=prefix+'_'+area+'_'
            return s[label+col]*100/(s[label+'n'].replace(0,np.nan) if col!='rev' else 1)
        x,y=get('lost'),get('kept')
        sel=(x-y).notna()
        v=(x-y).dropna().to_numpy();n=len(v)
        if n<3:continue
        obs=v.mean()
        signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))%2)
        null=signs@v/n
        results.append(dict(stage=stage,q=q,area=area,feat=col,n=n,lost=x[sel].mean(),kept=y[sel].mean(),diff=obs,p=(abs(null)>=abs(obs)-1e-10).mean()))
z=pd.DataFrame(results)
v=z.p.to_numpy();ix=v.argsort()
z['holm']=np.minimum(1,np.maximum.accumulate(v[ix]*np.arange(len(v),0,-1)))[np.argsort(ix)]
z.to_csv('phase.csv',index=False)
print(z[(z.feat=='v')|(z.holm<.05)].round(3).to_string(index=False))
g=g[g.tag.isin(a.tag)].merge(a[['tag','block','stage','q','anchor']],on='tag',suffixes=['','_key'])
g['rel']=(g.block-g.block_key)//32
g.to_csv('relative.csv.gz',index=False)
m=a.merge(pd.read_csv('cohort.csv')[['tag','gates','ever','first_i','first_block']],on='tag')
m['timing']=np.select([m.alert_before,m.ever],['before','same_or_later'],'none')
m.to_csv('timing.csv',index=False)
print(m.groupby(['stage','timing']).size())
print(p[p.stage=='reason'].groupby(['lost_alert_before','kept_alert_before']).size())
print(m.groupby('stage').apply(lambda d:pd.Series({'prior48':sum(d.prior_n>=48),'prior64':sum(d.prior_n>=64),'has64':sum(d.gates>=64),'here':sum(d.here_n>0)}),include_groups=False))

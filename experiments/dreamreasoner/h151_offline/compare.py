from pathlib import Path
import pandas as pd,numpy as np,os
from scipy.stats import t as student
os.chdir(Path(__file__).parent)
def holm(s):
 v=s.to_numpy();ix=v.argsort()
 return np.minimum(1,np.maximum.accumulate(v[ix]*np.arange(len(v),0,-1)))[np.argsort(ix)]
def save(a,name):pd.DataFrame(a).to_csv(name+'.csv',index=False,float_format='%.10g')
d=pd.read_csv('cases.csv')
w=pd.read_csv('digit_blocks.csv.gz')
res=[];tab=[]
def run(t,feat,time,scope,ctrl):
 t=t[t.groupby(['q','bench']).loss.transform('nunique')==2].copy()
 if len(t)<20 or t.loss.sum()<6:return
 X=np.column_stack([t.loss,np.ones(len(t)),np.log(t.bf_len),np.log1p(t[ctrl]),pd.get_dummies(t.q+'_'+t.bench,drop_first=True,dtype=float)])
 Y=t[feat].to_numpy()*100
 assert np.linalg.matrix_rank(X)==X.shape[1]
 B=np.linalg.pinv(X);b=B@Y
 u=pd.Series(B[0]*(Y-X@b),index=t.uid).groupby(level=0).sum()
 se=np.linalg.norm(u)*np.sqrt(len(u)/(len(u)-1))
 lim=student.ppf(.975,len(u)-1)*se
 res.append(dict(scope=scope,time=time,feat=feat,tasks=len(u),n=len(t),lost=t.loss.sum(),wrong=Y[t.loss==1].mean(),correct=Y[t.loss==0].mean(),diff=b[0],lo=b[0]-lim,hi=b[0]+lim,p=2*student.sf(abs(b[0]/se),len(u)-1)))
for j in [0,512,1024,2048,4096]:
 z=w if j==0 else w[w.block+32<=j]
 a=d[d.length>=j].merge(z.groupby('tag').sum(numeric_only=True).reset_index(),on='tag')
 for v in ['70','80']:
    a['rate'+v]=a['flips'+v]/a['eligible'+v].replace(0,np.nan)
    for q in 'QK':
        m=a[(a.q==q)&(a['eligible'+v]>0)]
        run(m,'rate'+v,j,q,'eligible'+v)
        for loss,s in m.groupby('loss'):
            tab.append(dict(q=q,loss=loss,time=j,threshold=v,ever=(s['flips'+v]>0).sum(),n=len(s),flips=s['flips'+v].sum(),eligible=s['eligible'+v].sum(),mean=s['rate'+v].mean()))
        run(m[~m.kind.isin(['loop','unfinished'])&(m.length<24576)],'rate'+v,j,q+'_finished','eligible'+v)
p=pd.read_csv('prefixes.csv')
for j,t in p[p.time.str.startswith('gate')].groupby('time'):
 for feat in ['v','pure','only','mixed']:
    t=t.copy()
    t[feat]=t[feat]/t.n
    run(t,feat,j,'joint','depth')
    run(t[~t['class'].isin(['loop','unfinished','review'])&(t.length<24576)],feat,j,'joint_finished','depth')
z=pd.DataFrame(res);z['family']=np.where(z.scope.str.startswith('joint'),'joint','digits')
z['holm']=z.groupby('family').p.transform(holm)
save(z,'extra');save(tab,'digit_summary')
print(z.query('(scope=="joint" and feat=="v") or (scope in ["K","Q"] and feat=="rate80") or holm<.05').round(4).to_string(index=False))
# Compare quantizers on the same task at exactly the same number of checks.
paired=[]
for j,t in p[p.time.str.startswith('gate')].groupby('time'):
 for uid,u in t.groupby('uid'):
    if len(u)!=2 or u.loss.nunique()<2:continue
    a,b=u.sort_values('loss',ascending=False).iloc
    paired.append(dict(uid=uid,lost=a.q,time=j,n=a.n,lost_count=a.v,retained_count=b.v,lost_pure=a.pure,kept_pure=b.pure))
save(paired,'discordant')
print(pd.DataFrame(paired).groupby(['time','lost']).lost_count.agg(['size','mean']))

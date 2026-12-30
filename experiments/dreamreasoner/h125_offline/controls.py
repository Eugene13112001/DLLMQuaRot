"""Exploratory confounder checks, stricter timing and identical-task sensitivity."""
from hypothesis import contrast
from fit import *
from metrics import auc
def main():
    t,a=load()
    l=t[t.role.eq('leader')].copy()
    l['conf_bin']=np.floor(l.p*20)
    l['elapsed']=np.digitize(l.lag,[2,3,5,9])
    l['prev_bin']=np.floor(l.prevp*5)
    l['old_bin']=np.floor(l.oldp*5)
    l['change_bin']=l.changes.clip(upper=2)
    l['drift_high']=l.drift26>l.drift26.median()
    both=l.groupby('uid')['mode'].nunique()
    prev=['mode','conf_bin','kind','elapsed']
    sets={'basic':prev,'exact_lag':prev[:-1]+['lag'],'token_history':prev+['lag_flip','last_flip'],
          'history_conf':prev+['lag_flip','last_flip','prev_bin','old_bin'],
          'current_and_prev':prev+['prev_bin','old_bin'],
          'within_task':['mode','uid','kind','elapsed'],'token_changes':prev+['change_bin']}
    results=[]
    for subset,g in [('full',l),('paired_tasks',l[l.uid.isin(both[both==2].index)]),('lag1',l[l.adjacent]),
                     ('stable',l[l.joint_high]),('prior_same',l[l.lag_flip.eq(0)]),('prior_changed',l[l.lag_flip.eq(1)])]:
        for q,z in [('all',g),*g.groupby('mode')]:
            for layer in layers:
                h=z['drift'+str(layer)]
                for name,keys in sets.items():
                    v=contrast(z,'revised',h>h.median(),keys)
                    results.append(dict(sample=subset,quant=q,layer=layer,controls=name,**v))
    x=pd.DataFrame(results)
    x.to_csv(O/'controls.csv',index=False)
    print(x.query("sample=='full' and quant=='all' and layer==26").round(5).to_string(index=False))
    print(x.query("sample=='full' and quant!='all' and controls=='basic' and layer==26").round(4).to_string(index=False))
    l.groupby(['mode','kind','lag_flip','drift_high']).agg(n=('point','size'),changed=('revised','mean'),conf=('p','mean'),lag=('lag','mean')).to_csv(O/'strata.csv')
    print(l.groupby(['drift_high']).agg(n=('point','size'),lag_flip=('lag_flip','mean'),last_flip=('last_flip','mean'),p=('p','mean'),revised=('revised','mean')))
    # Same tasks under both quantizers, and sample composition by layer.
    v=pd.read_csv(O/'predictions.csv.gz')
    u=v[(v.group=='leader')&(v.target=='revised')&(v.route=='cross')].merge(l[['point','revised','adjacent','joint_high','drift26','lag_flip']],on='point',validate='1:1')
    s=[]
    for label,g in [('all',u),('Pure',u[u.kind=='Pure']),('Mixed',u[u.kind=='Mixed'])]:
        b=g.groupby('uid')['mode'].nunique()
        sub=g[g.uid.isin(b[b==2].index)]
        for q,z in sub.groupby('mode'):
            y=z.revised.eq(1).to_numpy()
            s.append(dict(kind=label,quant=q,tasks=z.uid.nunique(),n=len(z),revised=y.sum(),rate=y.mean(),
                     **{k:auc(y,z[k].to_numpy()) for k in ['history','static','dynamic']}))
    m=pd.DataFrame(s);m.to_csv(O/'matched_tasks.csv',index=False)
    print(m.round(4).to_string(index=False))
if __name__=='__main__':main()

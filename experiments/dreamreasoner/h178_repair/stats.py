"""Exploratory task-level contrasts. One weight per task, paired sign flips."""
import itertools,hashlib,json
import pandas as pd,numpy as np
from pathlib import Path
O=Path('out/h178_repair')
read=lambda n:pd.read_csv(O/n,dtype={'key':str},low_memory=False)
a=read('all_pairs.csv.gz')
x=read('cases.csv')
a['premise']=a.key.isin(x.key)
a['unique_source']=a.Asource+'->'+a.Bsource
def summary(t,cols):
    return t.groupby(cols,dropna=False).agg(n=('key','size'),tasks=('uid','nunique'),states=('state','nunique'),
          pairs=('pair','nunique'),rejoin=('reset','sum'),target=('target_changed','sum'),same_block=('same_block','sum'),
          examined=('premise','sum'),graded=('delta','count'),primary=('primary','sum')).reset_index()
summary(a,['design','bench','mode','kind']).to_csv(O/'coverage.csv',index=False)
summary(a,['design','unique_source']).to_csv(O/'sources.csv',index=False)
x.groupby(['mode','kind','uid','A_stage','B_stage','direct','ref']).agg(n=('key','size'),states=('state','nunique'),
       pairs=('pair','nunique'),flip=('grade_flip','sum')).reset_index().to_csv(O/'stages.csv',index=False)
rng=np.random.default_rng(17801)
tests=[];details=[]
def test(group,scope,term,t,y):
    df=pd.DataFrame({'uid':t.uid,'val':y}).dropna()
    u=df.groupby('uid').val.mean()
    z=u.values;active=z[abs(z)>1e-12];n=len(active)
    if n<=16:
        sums=np.array([0.])
        for i in active:sums=np.r_[sums+i,sums-i]
        p=np.mean(abs(sums)>=abs(active.sum())-1e-10) if len(z) else np.nan
    else:
        ties=0
        for _ in range(100):
            sums=((2*rng.integers(2,size=(1000,n))-1)*active).sum(1)
            ties+=np.sum(abs(sums)>=abs(active.sum())-1e-10)
        p=(1+ties)/100001
    low=high=np.nan
    if len(u)>1:
        loo=(z.sum()-z)/(len(z)-1);low,high=min(loo),max(loo)
    info=dict(family=group,scope=scope,term=term)
    for k,v in u.items():details.append(dict(**info,uid=k,effect=v))
    tests.append(dict(**info,n=len(df),up=sum(df.val>0),down=sum(df.val<0),tasks=len(u),active=n,
        effect=u.mean(),loo_low=low,loo_high=high,p=p,method='exact' if n<=16 else 'MC'))
for scope,g in [('all',x),('H166',x[x.source_label=='H166']),('before',x[x.timing=='before']),
                 ('unique_texts',x.sort_values(['bl','step','key']).drop_duplicates('pair')),
                 ('no_rejoin',x[x.direct]),('clean',x[x.clean]),('Q',x[x['mode']=='Q']),('K',x[x['mode']=='K']),
                 ('Pure',x[x.kind=='Pure']),('Mixed',x[x.kind=='Mixed'])]:
    if scope!='unique_texts':
        q=g[g.ref=='B']
        test('direction',scope,'repair_B-A',q,q.repairB-q.repairA)
        test('direction',scope,'revision_B-A',q,q.A_stage.eq('keep').astype(int)-q.B_stage.eq('keep').astype(int))
    for k in ['target_changed','no_reset','mixed','conflict','early','changed_block']:
        y=g.groupby(['uid',k]).one_repair.mean().unstack().rename(columns={True:1,False:0}).reindex(columns=[0,1])
        y=(y[1]-y[0]).dropna().rename('value').reset_index()
        test('within',scope,k,y,y.value)
    g=g[g.one_repair.eq(1)&g.clean]
    test('final',scope,'grade_repair_minus_other',g,g.delta*(g.repairB-g.repairA))
f=O.parent/'h176_after/windows.csv.gz'
(O/'window_input.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest()}))
w=pd.read_csv(f,dtype={'key':str},low_memory=False)
z=x[x.one_repair==1][['key','uid','mode','pair','kind','direct','repairA','repairB']].merge(w[w.window.isin(['b1','b2','b4','b8'])],on='key')
for side in 'AB':
    z[side+'P_only']=z[side+'P']-z[side+'joint']
    z[side+'T_only']=z[side+'T']-z[side+'joint']
for k in ['P_only','T_only','joint','actual','edit']:
    z['diff_'+k]=((z['B'+k]-z['A'+k])*(z.repairB-z.repairA)).where(z.covered==1)
    for label,q in [('all',z),('no_rejoin',z[z.direct])]:
        for win,g in q.groupby('window'):
            test('future',label+'_'+win,k,g,g['diff_'+k])
z.to_csv(O/'repair_windows.csv',index=False)
c=read('context.csv.gz').merge(a,on=['key','uid'],validate='m:1')
res=[]
for (anchor,width),sub in c.groupby(['anchor','width']):
    for scope,g in [('primary',sub[sub.primary]),('direct',sub[sub.primary&sub.reset.eq(0)]),
                    ('Q',sub[sub.primary&sub['mode'].eq('Q')]),('K',sub[sub.primary&sub['mode'].eq('K')]),
                    ('Pure',sub[sub.primary&sub.kind.eq('Pure')]),('Mixed',sub[sub.primary&sub.kind.eq('Mixed')]),
                    ('premise',sub[sub.premise]),('value',sub[sub.design=='value'])]:
        for k in ['check','return']:
            q=g.dropna(subset=['A'+k,'B'+k])
            if scope in ['primary','direct']:
                name=f'{anchor}_{width}_{scope}'
                test('proxy',name,k+'_B-A',q,q['B'+k]-q['A'+k])
                e=q[q.delta.abs()==1]
                test('proxy',name,k+'_right-wrong',e,e.delta*(e['B'+k]-e['A'+k]))
            res.append(dict(scope=scope,anchor=anchor,width=width,measure=k,n=len(q),tasks=q.uid.nunique(),
                    A=q['A'+k].sum(),B=q['B'+k].sum(),both=(q['A'+k]*q['B'+k]).sum(),
                    different_numbers_both_check=sum(q.Acheck.eq(1)&q.Bcheck.eq(1)&q.same_numbers.eq(0))))
pd.DataFrame(res).to_csv(O/'proxy.csv',index=False)
stats=pd.DataFrame(tests)
for name,q in stats.dropna(subset=['p']).groupby('family'):
    p=q.p.sort_values()
    stats.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
stats.to_csv(O/'tests.csv',index=False)
pd.DataFrame(details).to_csv(O/'by_task.csv',index=False)
print(stats.groupby('family').agg({'p':['count','min'],'holm':'min'}))
print(stats[stats.scope.isin(['all','no_rejoin','fork_512_primary','text_512_primary'])].round(4).to_string(index=False))

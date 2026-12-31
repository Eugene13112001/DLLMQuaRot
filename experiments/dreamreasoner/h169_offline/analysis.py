"""Paired H169 analysis. Run from repository root after scan.py, rank.py, supplement.py and verify.py."""
from pathlib import Path
import orjson as js,gzip,pandas as pd,numpy as np,os
O=Path('out/h169_offline')
def save(df,name):
    df.to_csv(O/name,index=False,float_format='%.12g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
s=pd.DataFrame(map(js.loads,gzip.open(O/'scan.jsonl.gz')))
s=s[s.pair!='probe'].copy()
probes=pd.read_csv(O/'all_probes.csv')
assert probes.probe.nunique()==88 and probes.designated.sum()==88
a=pd.concat([s,probes],ignore_index=True)
keys=['platform','state','slot']
modekeys=keys+['mode']
# Only copy a BF result between identical inputs if all witnesses agree on this digit and action.
cols=['bt','bc','b_now','bh','b_op','b_tie']
known=a[a.bt.notna()]
don=known.groupby(keys)[cols].nunique()
good=don.index[don.max(axis=1)==1]
ref=known.drop_duplicates(keys).set_index(keys).loc[good,cols]
miss=a.bt.isna()
a.loc[miss,cols]=ref.reindex(pd.MultiIndex.from_frame(a.loc[miss,keys])).to_numpy()
a.loc[miss&a.bt.notna(),'pair']='matched'
a['ambiguous']=a.groupby(keys).target.transform('nunique')>1
a['decision_conflict']=a.groupby(modekeys)[['bt','b_now','qt','q_now']].transform('nunique').max(axis=1)>1
a['paired']=a.bt.notna()
a['valid']=a.paired&~a.ambiguous&~a.decision_conflict
save(a.groupby(['src','pair'],dropna=False).agg(rows=('slot','size'),states=('state','nunique'),valid=('valid','sum'),ambiguous=('ambiguous','sum'),conflict=('decision_conflict','sum')).reset_index(),'availability.csv')
save(a,'all_digits.csv.gz')
def measures(df):
    g=df.copy()
    for tag in ['q','b']:
        g[tag+'_wrong']=((g[tag+'_now']==1)&(g[tag+'t']!=g.target)).astype(int)
        g[tag+'_right']=g[tag+'_now']-g[tag+'_wrong']
        if tag+'c' in g:
            g[tag+'_threshold']=((g[tag+'c']>.9)&(g[tag+'t']!=g.target)).astype(int)
            g[tag+'_fallback']=g[tag+'_wrong']-g[tag+'_threshold']
    g['difference']=g.q_wrong-g.b_wrong
    return g
a=measures(a[a.valid])
h=measures(s[(s.src=='H35')&s.bt.notna()])
assert not h.duplicated(modekeys).any()
assert (h.groupby(modekeys).target.nunique()==1).all()
def unique(d):
    return d.assign(priority=d.pair.map({'direct':0,'probe':1,'matched':2})).sort_values(['priority','key','step']).drop_duplicates(modekeys)
direct=unique(a[a.pair=='direct'])
extended=unique(a)
def early(d):return d[(d.pending>0)&((d.q_now==1)|(d.b_now==1))]
def first(d):return early(d).sort_values(['key','step']).drop_duplicates(['key','block','slot'])
f=first(h)
same=set(f[f['mode']=='K'].uid)&set(f[f['mode']=='Q'].uid)
tests=[];bytask=[];rng=np.random.default_rng(16901)
def stats(x):
    v=np.asarray(x,float);w=v[v!=0];obs=abs(v.sum())
    if not len(v):return dict()
    if obs<1e-12:p=1.
    elif len(w)<=20:
        t=np.zeros(1)
        for e in w:t=np.r_[t+e,t-e]
        p=float(np.mean(abs(t)>=obs-1e-12))
    else:
        cnt=sum((abs((rng.integers(2,size=(1000,len(w)))*2-1)@w)>=obs-1e-12).sum() for _ in range(50))
        p=(cnt+1)/50001
    l,u=np.quantile(rng.choice(v,(20000,len(v))).mean(1),[.025,.975]) if len(w)>=2 else [None,None]
    return dict(delta=v.mean(),low=l,high=u,p=p,informative=len(w))
def test(label,d,metric='wrong',family='sensitivity'):
    for m in ['Q','K','both']:
        g=d if m=='both' else d[d['mode']==m]
        if g.empty:continue
        x,y='q_'+metric,'b_'+metric
        v=g.groupby(['uid','mode'])[[x,y]].mean().groupby('uid').mean()
        dif=v[x]-v[y]
        for u,r in v.iterrows():
            bytask.append(dict(scope=label,metric=metric,mode=m,uid=u,q=r[x],bf=r[y],delta=r[x]-r[y]))
        tests.append(dict(family=family,scope=label,metric=metric,mode=m,n=len(g),tasks=len(v),q=g[x].sum(),bf=g[y].sum(),
                    q_only=(g[x]>g[y]).sum(),bf_only=(g[x]<g[y]).sum(),both=((g[x]==1)&(g[y]==1)).sum(),
                    q_task_mean=v[x].mean(),bf_task_mean=v[y].mean(),**stats(dif)))
test('H35_first',f,family='primary')
for metric in ['threshold','fallback','now','right']:test('H35_first',f,metric,'mechanism')
for k,t in [('H35_all_active',early(h)),('H35_all_pending',h[h.pending>0]),('H35_same_tasks',f[f.uid.isin(same)]),
    ('H35_digit_predictions',f[f.qt.between(15,24)&f.bt.between(15,24)]),
    ('H35_common_wrong_prediction',f[(f.qt==f.bt)&(f.qt!=f.target)]),
    ('H35_no_fallback_ties',f[((f.q_tie==0)|(f.qh==1))&((f.b_tie==0)|(f.bh==1))]),
    ('H35_already_visible',h[(h.pending==0)&((h.q_now==1)|(h.b_now==1))]),
    ('H35_no_prior_edits',f[f.previous_edits==0]),('direct',early(direct)),('all',early(extended)),
    ('H168_designated',early(measures(probes[probes.designated==1]))),
    ('H168_all',early(unique(measures(probes)))),('rank_top_only',early(measures(pd.read_csv(O/'rank_choices.csv')))),
    ('other_direct',early(direct[direct.src!='H35']))]:test(k,t)
for name,g in f.groupby(f.uid.str.split('/').str[0]):test('H35_'+name,g)
for name,g in early(direct).groupby('src'):test('source_'+name,g)
# General confidence distribution at all H35 masks. Does not assess ground truth.
cv=pd.read_csv(O/'coverage.csv')
for m in ['Q','K','both']:
    z=cv[cv.src=='H35']
    if m!='both':z=z[z['mode']==m]
    w=z.assign(q=z.q90/z.slots,b=z.bf90/z.slots).groupby('uid')[['q','b']].mean()
    tests.append(dict(family='all_thresholds',scope='H35_masks',metric='cross90',mode=m,n=z.slots.sum(),tasks=len(w),q=z.q90.sum(),bf=z.bf90.sum(),
        q_only=z.early90.sum(),bf_only=z.late90.sum(),both=z.q90.sum()-z.early90.sum(),q_task_mean=w.q.mean(),bf_task_mean=w.b.mean(),**stats(w.q-w.b)))
    for u,r in w.iterrows():bytask.append(dict(scope='H35_masks',metric='cross90',mode=m,uid=u,q=r.q,bf=r.b,delta=r.q-r.b))
tab=pd.DataFrame(tests)
for _,group in tab.groupby('family'):
    p=group.p.sort_values()
    tab.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
save(tab,'tests.csv');save(pd.DataFrame(bytask),'by_task.csv')
save(f,'H35_first.csv');save(f[(f.q_wrong+f.b_wrong)>0],'H35_errors.csv')
save(extended,'paired_unique.csv.gz')
save(early(extended),'all_active.csv')
save(early(extended).groupby(['mode','q_now','b_now','q_wrong','b_wrong']).size().reset_index(name='count'),'decomposition.csv')
print('direct/extended',len(direct),len(extended),'tasks',extended.uid.nunique(),'initial',len(f),'common',len(same))
print(tab[tab.scope.isin(['H35_first','H35_masks','all','direct','H35_all_active'])][['scope','metric','mode','n','tasks','q','bf','q_only','bf_only','delta','low','high','p','holm']].round(6).to_string(index=False))

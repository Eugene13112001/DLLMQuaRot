"""Independent verification of paired endpoints, growth and regression diagnostics."""
from pathlib import Path
import numpy as np,pandas as pd,os,sys,hashlib,platform,json,scipy
from scipy.stats import ttest_rel,ttest_1samp
os.chdir(Path(__file__).parent)
if not __debug__:raise SystemExit('Run without -O')
archive='--archive' in sys.argv
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
if archive:
 for line in Path('SHA256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert sha(name)==digest,name
for (name,digest),f in zip(json.loads(Path('inputs.json').read_text()).items(),['gates.csv.gz','traces.csv','outcomes.csv','paired147.csv.gz','regression.py'],strict=True):
 assert digest==sha(f),name
p=pd.read_csv('pairs.csv.gz',dtype={'state':str})
a=pd.read_csv('effects.csv',dtype={'group':str})
t=pd.read_csv('model_inputs.csv',dtype={'state':str})
b=pd.read_csv('balance.csv')
r=pd.read_csv('paired_models.csv')
j=pd.read_csv('count_inputs.csv')
v=pd.read_csv('individual.csv')
assert len(p)==p.uid.nunique()==857
assert not j.duplicated(['uid','cap']).any()
assert (j.errors_Q<=j.eligible_Q).all() and (j.errors_K<=j.eligible_K).all()
assert not t.duplicated(['uid','window']).any()
for name,count in [('clean',816),('strict',331),('native_pair',291),('late',126),('prefix',268),('thirds',226),('mid',248)]:
 x=p[p[name]]
 assert len(x)==count
 assert (x.gap==x.h17_Q-x.h17_K-(x.native_Q-x.native_K)).all()
 s=a[a['sample'].eq(name)&a.bench.eq('all')]
 row=s[s.group=='any'].iloc[0]
 y=s[s.group.isin(['00','01','10','11'])]
 assert y.n.sum()==count and y.net_gap.sum()==x.gap.sum()
 assert abs(ttest_rel(x.delta_Q,x.delta_K).pvalue-row.p)<1e-8
 for q in 'QK':
    assert (x['delta_'+q]==1).sum()==row[q+'_fix']
    assert (x['delta_'+q]==-1).sum()==row[q+'_loss']
 v1=x[x.state.isin(['00','11'])].gap.sum()
 v2=x[x.state=='01'].gap.mean()+x[x.state=='10'].gap.mean()
 bal=100*(v1+v2*(x.native_Q!=x.native_K).sum()/2)/len(x)
 assert np.isclose(b[(b['sample']==name)&(b.metric=='balanced')].estimate.item(),bal)
# Rebuild ratios directly from individual checks, early/late comparisons and confidence intervals.
g=pd.read_csv('gates.csv.gz',low_memory=False)
changes=[]
u=p[p.late].copy()
for q in 'QK':
 for nm,ii in [('early',g.block.lt(1024)),('late',g.block.between(4096,8191))]:
    d=g[ii].copy()
    assert d.kind.notna().sum()>0
    z=d.kind.isin(['Mixed','token_only']).groupby(d.tag).mean()
    assert np.allclose(u['tag_'+q].map(z),u[nm+'_value_'+q])
 u['growth_'+q]=(u['late_value_'+q]-u['early_value_'+q])*100
u['growth_diff']=u.growth_Q-u.growth_K
for group,part in [('all',u),('same',u[u.native_Q==u.native_K]),('discordant',u[u.native_Q!=u.native_K]),('no_terminal',u[u.noterm]),('full',u[u.full_late])]:
 for k in ['Q','K','diff']:
    y=part['growth_'+k];stat=ttest_1samp(y,0);ci=stat.confidence_interval()
    changes.append(dict(group=group,measure=k,n=len(part),early=part['early_value_'+k].mean()*100 if k!='diff' else np.nan,late=part['late_value_'+k].mean()*100 if k!='diff' else np.nan,growth=y.mean(),lo=ci.low,hi=ci.high,p=stat.pvalue))
c=pd.DataFrame(changes)
ix=np.argsort(c.p.values)
c['holm']=np.minimum(1,np.maximum.accumulate(c.p.values[ix]*np.arange(len(c),0,-1)))[np.argsort(ix)]
if archive:pd.testing.assert_frame_equal(c,pd.read_csv('growth.csv'),check_dtype=False)
else:c.to_csv('growth.csv',index=False)
assert np.allclose(t.query('window=="late"').set_index('uid').exposure.sort_index()*100,u.set_index('uid').growth_diff.sort_index())
# FWL slope and direct out-of-sample residuals for both primary models.
z=t[t.window=='late'].copy()
bb=z.bench.where(z.bench!='math','omni')
for spec in ['base','adjusted']:
 cols=['n1','n0','level']
 mat=pd.concat([z[cols],pd.get_dummies(bb,dtype=float)],axis=1)
 if spec=='adjusted':mat=pd.concat([mat,pd.get_dummies(z.state,dtype=float,drop_first=True)],axis=1)
 X=mat.values;y=z.gap.values*100;f=z.exposure.values*10
 res=f-X@np.linalg.lstsq(X,f,rcond=None)[0]
 rr=r[(r.window=='late')&(r.metric=='value')&(r.spec==spec)].iloc[0]
 assert np.isclose(res@y/(res@res),rr.beta)
 for M,expected in [(X,rr.loo_base),(np.column_stack([X,f]),rr.loo_plus)]:
    errors=[]
    for i in range(len(M)):
        mask=np.arange(len(y))!=i
        errors.append((y[i]-M[i]@np.linalg.lstsq(M[mask],y[mask],rcond=None)[0])**2)
    assert np.isclose(np.mean(errors)/10000,expected)
assert np.isfinite(r[['beta','p','holm']].values).all() and (r.holm>=r.p-1e-8).all()
log=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,traces=len(pd.read_csv('traces.csv')),checks=len(g),outcome_pairs=len(p),paired_clean=int(p.clean.sum()),growth_pairs=len(u),primary_refits=4*len(u),models=len(r),individual_models=int(v.p.count()),bootstrap_tasks=20000,wild_samples=9999)
if not archive:Path('validation.json').write_bytes((json.dumps(log,indent=2)+'\n').encode())
print(c.head(3).to_string(index=False))
print('H148 OK',log)

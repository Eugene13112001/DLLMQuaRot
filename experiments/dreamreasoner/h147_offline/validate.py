from pathlib import Path
import pandas as pd,numpy as np,sys,json,hashlib,os,scipy,platform
from scipy.stats import t as student,fisher_exact
from regression import save,holm
os.chdir(Path(__file__).parent)
if not __debug__:raise RuntimeError('Assertions required')
check='--archive' in sys.argv
if check:
 for row in Path('SHA256.txt').read_text().splitlines():
    h,f=row.split('  ',1)
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def emit(x,k):
 if check:pd.testing.assert_frame_equal(x,pd.read_csv(k),check_dtype=False)
 else:save(x,k)
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
b=pd.read_csv('blocks.csv.gz')
p=pd.read_csv('prior.csv.gz')
assert b.passes.sum()==a.steps.sum()==4123763 and (b.groupby('tag').passes.sum().reindex(a.tag).values==a.steps.values).all()
assert p[['tag','n','block','label']].equals(g[['tag','n','block','label']])
assert (p.near_tokens+p.far_tokens+p.old_tokens==p.block).all()
assert g[g.kind.notna()].groupby('label').kind.nunique().eq(1).all()
assert g[g.kind.notna()].groupby('label').kind.first().to_list()==['same','token_only','Pure','Mixed']
d={k:x for k,x in b.groupby('tag')};gg={k:x for k,x in g.groupby('tag')}
for r in p.sample(250,random_state=147).itertuples():
 for pre,lo,hi in [('near',1,4),('far',5,64),('old',65,99999)]:
    z=gg[r.tag];w=z[(r.block-z.block).between(lo*32,hi*32)]
    assert len(w)==getattr(r,pre+'_n')
    assert np.isclose(w.label.isin([1,3]).mean(),getattr(r,pre+'_value'),equal_nan=True)
    assert np.isclose(w.label.eq(2).mean(),getattr(r,pre+'_pure'),equal_nan=True)
    z=d[r.tag];w=z[(r.block-z.block).between(lo*32,hi*32)]
    assert np.isclose(w.unc.sum()/w.passes.sum() if len(w) else np.nan,getattr(r,pre+'_unc'),equal_nan=True)
u=a[a.primary.eq(1)&~a.src.isin(['H82','H94'])]
m=g.merge(u,on='tag')
assert len(m)==126141
out=[]
for sample,x in [('observed',m),('full_window',m[m.length>=8192]),('no_terminal',m[m.native_terminal.eq(0)])]:
 for k,states in [('pure',[2]),('only',[1]),('mixed',[3]),('value',[1,3]),('order',[2,3])]:
    z=x.copy()
    z['y']=z.label.isin(states).astype(float)*100
    def pivot(w):return w.groupby(['uid','quant']).y.mean().unstack()
    j=pivot(z[z.block.lt(1024)]).join(pivot(z[z.block.between(4096,8191)]),rsuffix='_late').dropna()
    for q in ['Q','K','Q-K']:
        def score(t):return j[q+t] if q!='Q-K' else j['Q'+t]-j['K'+t]
        early,late=score(''),score('_late');r=late-early;n=len(r);se=r.std()/np.sqrt(n)
        ci=student.ppf(.975,n-1)*se
        out.append(dict(sample=sample,metric=k,q=q,n=n,early=early.mean(),late=late.mean(),diff=r.mean(),lo=r.mean()-ci,hi=r.mean()+ci,p=2*student.sf(abs(r.mean()/se),n-1)))
y=pd.DataFrame(out);y['holm45']=holm(y.p)
emit(y,'sensitivity.csv')
z=pd.read_csv('paired_depth.csv')
for r in y.query('sample=="observed"').itertuples():
 w=z[(z.metric==r.metric)&(z['sample']=='primary')&(z.window=='4-8k')&(z['quant']==r.q)].iloc[0]
 assert w.n==r.n and abs(w['diff']-r.diff)<1e-6
ep=pd.read_csv('endpoints.csv.gz')
assert not ep.duplicated(['uid','quant','window']).any()
assert (ep.length>=ep.window).all()
pairs=pd.read_csv('paired_endpoints.csv.gz')
rows=[]
assert pairs.window_Q.eq(pairs.window_K).all()
for h,x in pairs.groupby('window_Q'):
 for k in ['pure','only','mixed','order','value']:
    sub=x.dropna(subset=['native_Q','native_K'])
    sub=sub[sub.native_Q!=sub.native_K]
    diff=(sub[k+'_Q']-sub[k+'_K'])*(sub.native_K-sub.native_Q)
    qw=sub.native_Q.eq(0)
    cells=[[int((qw&(diff>0)).sum()),int((qw&(diff<0)).sum())],[int((~qw&(diff<0)).sum()),int((~qw&(diff>0)).sum())]]
    fp=fisher_exact(cells).pvalue
    rows.append(dict(window=h,metric=k,Qwrong_Qhigher=cells[0][0],Qwrong_Khigher=cells[0][1],Kwrong_Qhigher=cells[1][0],Kwrong_Khigher=cells[1][1],fisher=fp,discordant=len(sub),wrong_higher=int((diff>0).sum()),right_higher=int((diff<0).sum()),ties=int((diff==0).sum())))
ds=pd.DataFrame(rows);ds['holm20']=holm(ds.fisher);emit(ds,'discordant.csv')
t=pd.read_csv('answer_effects.csv')
assert t.holm.between(0,1).all() and (t.holm>=t.p-1e-8).all()
log=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,total=len(a),native=len(u),total_checks=len(p),native_checks=len(m),blocks=len(b),passes=int(b.passes.sum()),history_rechecked=250,answer_tests=int(t['sample'].eq('all').sum()),significant_after_holm=int(t.holm.lt(.05).sum()))
if not check:Path('validation.json').write_bytes((json.dumps(log,indent=2)+'\n').encode())
print(log)
print(y.query("sample=='full_window' and metric in ['mixed','value']").round(6).to_string(index=False))
print(ds.query('window==1024').to_string(index=False))

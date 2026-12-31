"""Additional checks of the exploratory association, using only historical native runs."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,orjson as js,gzip,hashlib
from scipy.stats import t as student
R=Path.cwd()/'out';O=R/'h170_offline'
p=pd.read_csv(R/'h148_offline/panel.csv.gz')
v=pd.read_csv(O/'H115_tasks.csv').merge(p.loc[p.tag.notna(),['tag','role','term','complete','conditional','strict','swap0_block','swaps']],on='tag',validate='1:1')
v=v[v.role=='native'].copy()
v['deficit']=-v['shift']
v['Y']=100*v.delta
v['logchecks']=np.log1p(v.steps)
v['cap']=(v.complete==0).astype(float)
v['loop']=v.term.astype(float)
v['loglen2']=v.loglen**2
v['rank']=v.groupby('mode').deficit.rank(pct=True)
v['cut']=v.groupby('mode').deficit.transform(lambda x:x.clip(x.quantile(.025),x.quantile(.975)))
z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
man=js.loads(z.read('manifest.json'))
v['common']=v.uid.duplicated(keep=False)
for i,r in v.iterrows():
    path='traces/'+r.tag+'.jsonl.gz';raw=z.read(path);assert hashlib.sha256(raw).hexdigest()==man[path]
    a=list(map(js.loads,gzip.decompress(raw).splitlines()))
    assert len(a)==r.steps
    for name,q in [('early',[x for x in a if x['block']<1024]),('first',a[:1]),('first5',a[:5] if len(a)>=5 else []),
            ('pre',[x for x in a if x['block']<r.swap0_block] if r.swaps>0 else a),('full',a)]:
        if not q:continue
        qt=np.concatenate([x['probs'] for x in q]);bf=np.concatenate([x['bf_probs'] for x in q])
        v.at[i,name]=100*(bf-qt).mean()
        if name=='full':assert np.isclose(v.at[i,name],r.deficit)
v.to_csv(O/'native_audit.csv',index=False)
rows=[]
def fit(g,mode,name,x,y,extra):
    g=g.dropna(subset=[x,y]+extra)
    a=g[x].values;out=g[y].values
    if len(g)<20 or np.std(a)==0:return
    control=g[extra].loc[:,g[extra].nunique()>1].to_numpy(dtype=float)
    X=np.column_stack([np.ones(len(g)),(a-a.mean())/a.std(ddof=1),control,pd.get_dummies(g.bench,drop_first=True,dtype=float)])
    if np.linalg.matrix_rank(X)!=X.shape[1]:return
    l=np.linalg.pinv(X);b=l@out;h=(l.T*X).sum(1)
    if max(h)>.99999:return
    se=np.linalg.norm(l[1]*(out-X@b)/(1-h))
    df=len(g)-X.shape[1];t=student.ppf(.975,df)
    rows.append(dict(mode=mode,name=name,x=x,n=len(g),beta=b[1],low=b[1]-t*se,high=b[1]+t*se,p=2*student.sf(abs(b[1]/se),df)))
for mode,d in v.groupby('mode'):
    base=['native','loglen']
    for name,s in [('all',d),('paired',d[d.common]),('only_complete',d[d.complete==1]),('no_loop',d[~d.term]),('complete_no_loop',d[(d.complete==1)&~d.term]),
                    ('strict',d[d.strict_pair]),('only_initial_errors',d[d.native==0]),('only_initial_right',d[d.native==1]),
                    ('exclude_two_largest',d.drop(d.deficit.nlargest(2).index))]+[('without_'+bench,d[d.bench!=bench]) for bench in sorted(d.bench.unique())]:
        fit(s,mode,name,'deficit','Y',base)
    for x in ['deficit','cut','rank','early','first5','first','pre','absolute']:
        fit(d,mode,'adjusted',x,'Y',base+['loop','cap','loglen2','logchecks'])
    for x in ['early','first','first5','pre']:
        fit(d,mode,'simple',x,'Y',['native'])
j=v[v['mode']=='Q'].merge(v[v['mode']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
j['Y']=j.Y_Q-j.Y_K
j['length']=j.loglen_Q-j.loglen_K
j['loops']=j.loop_Q-j.loop_K
j['caps']=j.cap_Q-j.cap_K
for x in ['deficit','cut','rank','early','first5','pre','absolute','rank_disagree']:
    j[x]=j[x+'_Q']-j[x+'_K']
    fit(j,'Q-K','paired',x,'Y',['native_Q','native_K','length'])
    fit(j,'Q-K','adjusted',x,'Y',['native_Q','native_K','length','loops','caps'])
    fit(j[(j.complete_Q==1)&(j.complete_K==1)&~j.term_Q&~j.term_K],'Q-K','complete_no_loop',x,'Y',['native_Q','native_K','length'])
j.to_csv(O/'native_pairs.csv',index=False)
t=pd.DataFrame(rows)
p=t.p.sort_values()
t.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
t.to_csv(O/'sensitivity.csv',index=False)
print(len(v),len(j),len(t))
print(t[((t['mode']=='Q')&t.x.isin(['deficit','early','pre']))|((t['mode']=='Q-K')&(t.x=='deficit'))|(t.holm<.05)].round(5).to_string(index=False))

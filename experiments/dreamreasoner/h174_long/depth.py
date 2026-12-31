"""Descriptive audit of saved trajectories. Run at repository root with Python."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student

out = Path('out/h174_long')
out.mkdir(exist_ok=True, parents=True)
rng = np.random.default_rng(174175)
inputs = []
def read(folder, file, cols=None):
    f = Path('out')/folder/(file+'.csv.gz')
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    assert h+'  '+f.name in (f.parent/'SHA256.txt').read_text().splitlines()
    inputs.append(dict(file=str(f), sha256=h))
    return pd.read_csv(f,usecols=cols)

d = read('h172_offline','H35','uid mode state block step masks order token_bf g bg bmax gate'.split())
h = read('h171_offline','gates','uid mode state block step mismatch net fixed spoiled q_relative l_relative untied'.split())
c = read('h173_offline','h144_states')
assert (len(d),len(h),len(c)) == (454734,31138,118)
assert len(d.drop_duplicates(['state','mode'])) == len(d)
j = d[d.gate==1].merge(h,on=['mode','uid','state','block','step'],validate='one_to_one')
assert len(j)==len(h) and (j.order==j.mismatch).all()
assert (j.net==j.fixed-j.spoiled).all()
pd.DataFrame(inputs).to_csv(out/'inputs.csv',index=False)
d['T'] = d.token_bf
d['P'] = d.order
d['TP'] = d['T']*d.P
d['P_only'] = d.P-d.TP
d['T_only'] = d['T']-d.TP
d['neither'] = 1-d.P-d.T_only
d['step_count'] = 1
d['band'] = pd.cut(d.block,[-np.inf,32,1024,4096,8192,16384,np.inf],right=False)
cols = ['P','T','TP','P_only','T_only','neither']
d.groupby(['band','mode'],observed=True).agg({'uid':'nunique','step_count':'sum',**{x:'mean' for x in cols}}).to_csv(out/'all_bands.csv')
def windows(x):
    y = x[x.block.between(32,1023) | x.block.between(4096,8191)].copy()
    y['time'] = np.where(y.block<1024,0,1)
    return y
def balanced(y,fields):
    m = y.groupby(['uid','mode','time'])[fields].mean()
    ok = m.groupby(level='uid').size()
    return m[m.index.get_level_values('uid').isin(ok[ok==4].index)]

stats = []
def contrast(label,m,fields):
    wide=m.unstack(['mode','time']).sort_index()
    n=len(wide)
    assert n>=2 and not wide.isna().any().any()
    weights=rng.multinomial(n,np.ones(n)/n,size=20000)/n
    m.to_csv(out/(label+'_tasks.csv'))
    for f in fields:
        a=wide[f]
        early={q:a[q,0].values for q in 'QK'}
        late={q:a[q,1].values for q in 'QK'}
        for b in (early,late):
            b['Q-K']=b['Q']-b['K']
        for q in ['Q','K','Q-K']:
            v=late[q]-early[q]
            low,high=np.quantile(weights@v,[.025,.975])
            se=v.std(ddof=1)/np.sqrt(n)
            p=2*student.sf(abs(v.mean())/se,n-1) if se else float(not v.mean())
            stats.append(dict(panel=label,metric=f,mode=q,tasks=n,early=early[q].mean(),
                              late=late[q].mean(),delta=v.mean(),lo=low,hi=high,p=p))
    print(label,n,flush=True)

strict = windows(d[(d.g>0)&(d.bg>0)&(d.bmax<=.90)])
main=balanced(strict,cols)
contrast('rank',main,cols)
contrast('rank_inclusive',balanced(windows(d),cols),cols)
# Match the empirical mixture of BF position gap, confidence and mask count
# within each task, restricting to common support in all four cells.
strict['gap']=np.digitize(strict.bg,[.03,.10,.25,.5])
strict['score']=np.digitize(strict.bmax,[.4,.6,.8])
strict['width']=np.digitize(strict.masks,[5,13])
by=['uid','gap','score','width']
g=strict.groupby(by+['mode','time'])[cols+['step_count']].sum()
g=g[g.groupby(level=by).step_count.transform('size')==4]
w=g.groupby(level=by).step_count.transform('min')
adj=g[cols].div(g.step_count,axis=0).mul(w,axis=0)
grp=['uid','mode','time']
adjusted=adj.groupby(level=grp).sum().div(w.groupby(level=grp).sum(),axis=0)
contrast('matched',adjusted,cols)
jj=windows(j)
jj['residual']=jj.mismatch-jj.net
jj['reduction']=jj.q_relative-jj.l_relative
mf=['mismatch','residual','net','q_relative','l_relative','reduction']
contrast('gate',balanced(jj,mf),mf)
contrast('gate_untied',balanced(jj[jj.untied==1],mf),mf)
assert (c.groupby('input_sha')['mode'].nunique()==2).all() and c.input_sha.nunique()==59
cf=['K_propagated','V_propagated','K_local','V_local','rank_rms']
z=c.groupby(['uid','length','mode'])[cf].mean().reset_index()
z=z[z.groupby('uid').length.transform('nunique')>1].copy()
z['time']=(z.length>z.groupby('uid').length.transform('min')).astype(int)
contrast('cache',balanced(z,cf+['length']),cf)
z.to_csv(out/'cache_lengths.csv',index=False)
r=pd.DataFrame(stats)
# Single exploratory Holm family including sensitivity variants.
p=r.p.values
ix=np.argsort(p)
r.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
r.to_csv(out/'contrasts.csv',index=False)
pd.DataFrame([dict(strict_rows=len(strict),paired_rows=int(strict.uid.isin(main.index.get_level_values(0)).sum()),
                   matched_weight=int(w.sum()),gate_rows=len(jj),total_tests=len(r))]).to_csv(out/'counts.csv',index=False)
print(r[(r.panel.isin(['rank','matched','gate','cache'])) & r.metric.isin(['P','TP','net','K_propagated','V_propagated','l_relative'])].round(5).to_string(index=False))

# Sensitivity to incomplete late windows and individual tasks. No further p values.
deep = d.groupby(['uid','mode']).block.max().unstack().min(axis=1)
check=[]
for name in ['rank','matched','rank_inclusive']:
    frame=pd.read_csv(out/(name+'_tasks.csv')).set_index(['uid','mode','time'])
    for metric in ['P','TP','T']:
        wide=frame[metric].unstack(['mode','time'])
        gap=(wide['Q',1]-wide['Q',0])-(wide['K',1]-wide['K',0])
        for sample,v in [('all',gap),('reached_8192',gap[deep.loc[gap.index]>=8192])]:
            loo=(v.sum()-v)/(len(v)-1)
            check.append(dict(panel=name,sample=sample,n=len(v),metric=metric,positive=(v>0).sum(),
                              delta=v.mean(),minimum_loo=loo.min(),maximum_loo=loo.max()))
pd.DataFrame(check).to_csv(out/'sensitivity.csv',index=False)

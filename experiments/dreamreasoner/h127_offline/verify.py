"""Independent checks, cluster AUC intervals, null-score robustness and controlled branch excerpts."""
import pandas as pd,numpy as np,zipfile,hashlib,sys,json,tokenizers
from pathlib import Path
from scipy.special import expit
from scipy.stats import rankdata
D=Path('out/h127_offline')
def r(f):return pd.read_csv(D/f,low_memory=False)
def save(t,name):pd.DataFrame(t).to_csv(D/name,index=False,lineterminator='\n',float_format='%.10g')
v=json.loads((D/'validation.json').read_text())
for name,dig in v['inputs'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==dig
x=r('forks.csv.gz').set_index('id',drop=False)
m=x.query('primary and source=="historical" and delta==delta')
assert len(m)==1308 and m.fid.is_unique and len(m[m.exact])==231
assert (x.a0.ne(x.a1)==x.ra).all() and (x.b0.ne(x.b1)==x.rb).all()
assert (x.loc[x['local'].notna(),'local']==x[['ra','rb','third']].max(axis=1)[x['local'].notna()]).all()
for o in json.loads((D/'risk_models.json').read_text()):
    g=x[(x['mode']==o['target'])&(x.fold==o['fold'])]
    a=g['top mean std masks step A dp0 last0 changes0'.split()].values
    assert np.max(abs(expit(np.c_[np.ones(len(g)),(a-o['mean'])/o['std']]@o['coef'])-g.risk))<1e-8
rng=np.random.default_rng(12702)
def auc_ci(t,score,target):
    y=t[target].to_numpy();s=t[score].to_numpy()
    a=y==1;b=y==0
    u,i=np.unique(t.uid,return_inverse=True)
    stats=dict(n=len(t),tasks=len(u),positive=int(a.sum()),negative=int(b.sum()))
    if min(a.sum(),b.sum())==0:return stats
    ds=s[a,None]-s[b][None,:]
    mat=np.zeros((len(u),len(u)))
    np.add.at(mat,(i[a,None],i[b][None,:]),(ds>0)+.5*(ds==0))
    point=mat.sum()/(a.sum()*b.sum())
    assert abs(point-(rankdata(s)[a].sum()-a.sum()*(a.sum()+1)/2)/(a.sum()*b.sum()))<1e-8
    stats['auc']=point
    if min(len(set(i[a])),len(set(i[b])))>=5:
        w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=10000).astype(float)
        den=(w@np.bincount(i[a],minlength=len(u)))*(w@np.bincount(i[b],minlength=len(u)))
        score=(w@mat*w).sum(1)
        stats['lo'],stats['hi']=np.quantile(score[den>0]/den[den>0],[.025,.975])
    return stats
hid=x.loc[pd.read_csv('out/h126_offline/answer.csv.gz').id]
hid=hid[hid.aligned.eq(True)]
out=[]
for sample,g,score in [('main',m,'risk'),('exact',m[m.exact],'risk'),('hidden',hid,'hidden_risk')]:
    for mode in ('all','Q','K'):
        for kind in ('all','Pure','Mixed'):
            z=g[((g['mode']==mode)|(mode=='all'))&((g.kind==kind)|(kind=='all'))]
            for target in ['ra','any_flip','sign']:
                w=z if target!='sign' else z[z.any_flip==1].copy().assign(sign=lambda t:t.delta.eq(1).astype(int))
                out.append(dict(sample=sample,mode=mode,kind=kind,target=target,**auc_ci(w,score,target)))
save(out,'auc.csv')
t=r('summary.csv')
pairs=r('matches.csv')
for (scope,des),g in pairs.groupby(['scope','design']):
    assert g.L.is_unique and g.R.is_unique and not set(g.L)&set(g.R)
    l=x.loc[g.L].reset_index(drop=True);h=x.loc[g.R].reset_index(drop=True)
    assert l.kind.equals(h.kind) and l['mode'].equals(h['mode'])
    score=g.score.iloc[0]
    assert np.allclose(abs(l[score]-h[score]),g.dist) and g.dist.max()<=(.020001 if scope=='strict_cal' else .050001)
    if des in ('direction','impact'):assert l.ra.equals(h.ra)
    if scope!='primary':continue
    for j,k in t[t.design==des].iterrows():
        v0=k['var']
        ok=l[v0].notna()&h[v0].notna()
        left=l[ok];right=h[ok]
        assert ok.sum()==k.n and np.isclose(left[v0].mean()-right[v0].mean(),k.delta)
        # Task sign randomization of pooled-null score. Requires sign symmetry under the null.
        g0=pd.concat([left[['uid',v0]].assign(group=1),right[['uid',v0]].assign(group=-1)])
        a=((g0[v0]-g0[v0].mean())*g0.group).groupby(g0.uid).sum().to_numpy()
        a=a[abs(a)>1e-10]
        cnt=0
        for _ in range(10):
            z=(2*rng.integers(0,2,(10000,len(a)),dtype=np.int8)-1)@a
            cnt+=int((abs(z)>=abs(a.sum())-1e-10).sum())
        t.loc[j,'null_p']=(1+cnt)/100001
ix=t.sort_values('null_p').index
t.loc[ix,'null_holm30']=np.minimum(1,np.maximum.accumulate(t.loc[ix,'null_p']*np.arange(30,0,-1)))
save(t,'robustness.csv')
f=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/h123a.zip'
sha=hashlib.sha256(f.read_bytes()).hexdigest()
assert sha=='80e8083acc7a88203663ed2e5e5b8120fbeb64fa893657f1642c547797d5b0e7'
dec=tokenizers.Tokenizer.from_file('out/h100_offline/tokenizer.json')
arms=[]
cf=r('four_arms.csv')
with zipfile.ZipFile(f) as z:
    assert z.testzip() is None
    for line in z.read('SHA256.txt').decode().splitlines():assert hashlib.sha256(z.read(line[66:])).hexdigest()==line[:64]
    for _,row in cf.iterrows():
        for arm in 'ABCE':
            path='results/'+row.fid+'_'+arm+'/'
            raw=z.read(path+'result.json')
            meta=json.loads(z.read(path+'meta.json'))
            assert meta['result_sha']==hashlib.sha256(raw).hexdigest()
            seq=json.loads(raw)['token_ids']
            b=row.bl
            assert seq[b+row.A_pos]==(row.a1 if arm=='B' else row.a0)
            assert seq[b+row.B_pos]==(row.b1 if arm=='A' else row.b0)
            arms.append(dict(fid=row.fid,uid=row.uid,mode=row['mode'],kind=row.kind,arm=arm,score=row[arm],eos=row['eos_'+arm],length=len(seq),
                context=dec.decode(seq[max(0,b-32):b+64]),end=dec.decode(seq[-80:])))
assert len(arms)==148
save(arms,'contexts.csv')
v.update(h123a_sha256=sha,verified_arms=len(arms),checked_matches=len(pairs),auc_seed=12702)
(D/'checks.json').write_text(json.dumps(v,indent=2))
print('Checked all scores, pairs, confidence intervals, input hashes, controlled arms')

# Exploratory symmetric proxy. Model learned on leaders, b is typically not a leader.
x=x.copy()
for o in json.loads((D/'risk_models.json').read_text()):
    g=x[(x['mode']==o['target'])&(x.fold==o['fold'])]
    a=g['top mean std masks step B dp1 last1 changes1'.split()].values.copy()
    a[:,0]-=g.gap.to_numpy()
    x.loc[g.index,'risk_b_proxy']=expit(np.c_[np.ones(len(g)),(a-o['mean'])/o['std']]@o['coef'])
x['side_score']=x.risk_b_proxy-x.risk
save(x[['id','fid','risk','risk_b_proxy','side_score']],'two_risks.csv')
out=[]
for sample,g in [('primary',x.loc[m.index]),('exact',x.loc[m[m.exact].index]),('bf_b',x.loc[m[m.ref=='B'].index])]:
    for q in ['all','K','Q']:
        for k in ['all','Pure','Mixed']:
            w=g[((g['mode']==q)|(q=='all'))&((g.kind==k)|(k=='all'))].copy()
            w['only_b']=w.rb
            w['gain']=w.delta.eq(1).astype(int)
            for target,score,z in [('rb','risk_b_proxy',w),('only_b','side_score',w[w.ra!=w.rb]),('gain','side_score',w[w.any_flip==1])]:
                out.append(dict(sample=sample,q=q,kind=k,score=score,target=target,**auc_ci(z,score,target)))
save(out,'two_risk_auc.csv')

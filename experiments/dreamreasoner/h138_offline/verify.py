"""Independently verify alignment and replay the fitted models on disjoint test folds."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js,hashlib,gzip
from scipy.stats import mannwhitneyu
from scipy.special import expit
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
def lines(k):return map(js.loads,gzip.open(D/(k+'.jsonl.gz')))
def sha(b):return hashlib.sha256(b).hexdigest()
def auc(y,v):
    y=y>0
    return mannwhitneyu(v[y],v[~y],method='asymptotic').statistic/sum(y)/sum(~y)
def check(a,b):
    assert np.allclose(a,b,rtol=1e-8,atol=1e-8)
src=js.loads((D/'sources.json').read_bytes())
for n in ['blocks.jsonl.gz','control.jsonl.gz','timing.csv','controls_annotated.csv','vocab.json','teacher.csv','extra_contrasts.csv']:
    assert sha((D/n).read_bytes())==src['137/'+n]
m={i:(l,h) for i,l,h in lines('blocks')}
past={(k,n):(b,s,ph,prev,cur) for k,n,b,s,ph,prev,cur in lines('prior')}
base=read('timing.csv').set_index('id')
v=read('joined_predictions.csv');a=read('token_predictions.csv')
o=read('at_plus1.csv.gz')
assert len(m)==3670 and len(o)==7340 and o.key1.nunique()==4404
assert o[o.actions==2].key1.nunique()==1 and o[o.actions==2].main.sum()==0
for r in o.itertuples():
    path=m[r.id][int(r.side=='a')]
    j=path[1][0].index(r.pos)
    assert r.at1==path[1][1][j] and bool(r.now)==(r.pos in path[1][3])
    check(r.p1,path[1][2][j])
    final=next(w[c.index(r.pos)] for h,t,p,c,w,q in path[1:] if r.pos in c)
    assert (final!=r.at1)==bool(r.revised)
assert len(a)==846 and a.revised.sum()==157 and a.now.sum()==0
assert len(v)==304 and v.uid.nunique()==178 and v.effect.abs().sum()==67
assert v.state.is_unique and v.effect.sum()==1 and v.later_change.sum()==87
for r in v.itertuples():
    u=base.loc[r.id];left,right=m[r.id]
    l,h=past[u.left,u.ln],past[u.right,u.rn]
    assert l[:4]==h[:4] and left[0][:3]==right[0][:3]
    b,s,(idx,t,p,c,w,q)=l[3];assert len(c)==1 and b==r.bl and s+1==r.step
    remaining=[x for x in idx if x not in c]
    assert sorted(remaining,key=lambda k:(-p[idx.index(k)],k))[0]==r.pos
    assert sum(y>p[idx.index(r.pos)] for y in p)==1 and t[idx.index(r.pos)]==r.old
    now,wait=(left,right) if r.pos==u.A else (right,left)
    assert now[0][3]==[r.pos] and now[0][4]==[r.at1] and r.pos not in wait[0][3]
    assert r.effect==r.wait_grade-r.now_grade==(u.goldB-u.goldA)*(1 if r.pos==u.A else -1)
    assert (r.at1!=r.wait_token)==bool(r.later_change)
f=read('after_block.csv');diff={i:(x,y) for i,x,y in lines('first_difference')}
g=f[(f.effect!=0)&(f.path=='same')]
assert len(g)==42 and g.effect.sum()==0
for r in g.itertuples():
    x,y=diff[r.id]
    assert x[:6]==y[:6] and x[6]!=y[6]
    l,h=m[r.id]
    def vals(z):return dict((j,k) for _,_,_,c,w,_ in z for j,k in zip(c,w))
    assert vals(l)==vals(h)
weights=dict(np.load(D/'models.npz'));c=js.loads((D/'config.json').read_bytes())
assert len(weights)==600
n=0;preds={};fold={}
for r in read('splits.csv').itertuples():
    z=v if r.endpoint=='value' else a
    key=(r.split,r.endpoint)
    if key not in fold:fold[key]=np.array([int(sha(f'H138|{r.split}|{k}'.encode()),16)%5 for k in z.uid])
    ix=fold[key];mode,k=r.holdout.split('_')
    tr=(ix!=int(k))&(z['mode'].values!=mode);te=(ix==int(k))&((z['mode'].values==mode)|(mode=='All'))
    assert sum(tr)==r.train and sum(te)==r.test and not set(z.uid[tr])&set(z.uid[te])
    if r.route=='cross':assert set(z['mode'][tr]).isdisjoint(z['mode'][te])
    X=z[c[r.features]].values.astype(float)
    w=weights[r.name];size=X.shape[1]+1;mean=w[size:2*size-1];sd=w[2*size-1:]
    check(X[tr].mean(0),mean);check(X[tr].std(0).clip(1e-6),sd)
    R=np.column_stack([np.ones(len(X)),((X-mean)/sd).clip(-5,5)])
    y=R@w[:size]
    if r.endpoint=='token':
        y=expit(y);pen=w[:size].copy()*10;pen[0]=0
        check(R[tr].T@(z.revised.values[tr]-y[tr]),pen)
    else:check(R[tr].T@(z.effect.values[tr]-y[tr]),w[:size]*20)
    method=r.route+'_'+r.features
    if not r.split:
        check(y[te],z.loc[te,method])
        if r.endpoint=='token':
            test=(v.fold==int(k))&((v['mode']==mode)|(mode=='All'))
            assert not set(v.uid[test])&set(z.uid[tr])
            S=((v.loc[test,c[r.features]].values-mean)/sd).clip(-5,5)
            check(expit(w[0]+S@w[1:size]),v.loc[test,r.route+'_risk_'+r.features])
    preds.setdefault((r.split,r.endpoint,method),np.full(len(z),np.nan))[te]=y[te];n+=sum(te)
for r in read('repeated.csv').itertuples():
    y=preds[r.iteration,r.endpoint,r.method];assert np.isfinite(y).all()
    if r.endpoint=='value':
        j=v.effect!=0;check(auc(v.effect.values[j],y[j]),r.auc);assert v.effect[y>0].sum()==r.net
    else:check(auc(a.revised.values,y),r.auc)
for r in read('diagnostics.csv').query("mode=='All' and kind=='All' and score=='low_p1'").itertuples():
    d={'utility':v[v.effect!=0],'paired':v,'observed':a}[r.scope]
    label={'utility':'effect','observed':'revised','paired':'later_change'}[r.scope]
    check(auc(d[label].values,-d.p1.values),r.auc)
assert (D/'H138_Cases.html').read_text(encoding='utf-8').count('<article ')==304
result=dict(verified=True,models=len(weights),predictions=int(n),replications=len(preds),pairs=len(m),shifted=len(v),original=len(a),after_block=len(g),cards=304)
print(result);(D/'validation.json').write_bytes(js.dumps(result,option=js.OPT_INDENT_2))

from common import *
import re
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
import platform,scipy
orig=pd.read_csv(src(155,'cases.csv'),keep_default_na=False,dtype=str)
labels=get(src(155,'dependence.csv'))
cov=get('coverage.csv')
assert orig.key.equals(cov.key) and labels.n.equals(cov.n)
# The target is defined before any token is committed. Never use operand_end as a label.
def arithmetic(pattern,proposal):
 a,op,b,start=re.fullmatch(r'([\d·]+)\s*([*×+−\-]|\\times|\\cdot)\s*([\d·]+)\s*=\s*(.*)·',pattern).groups()
 assert (a+b).count('·')==1
 ops=[];prefix=start.replace('−','-')
 for digit in '0123456789':
  x,y=a.replace('·',digit),b.replace('·',digit)
  if digit!=proposal and any(len(z)>1 and z[0]=='0' for z in [x,y]):continue
  x,y=int(x),int(y)
  v=str(x+y if op=='+' else x-y if op in '-−' else x*y)
  if v.startswith(prefix) and len(v)>len(prefix) and v[len(prefix)].isdigit():ops.append((digit,v[len(prefix)]))
 f=a if '·' in a else b
 return ops,dict(mul=int(op not in '+-−'),sub=int(op in '-−'),digits1=len(a),digits2=len(b),missing_left=int('·' in a),place=len(f)-1-f.index('·'),prefix=len(prefix),sign=int(prefix.startswith('-')))
feats=[];checks=[]
for i,r in orig.iterrows():
 options,feat=arithmetic(r.pattern,r.operand)
 target=len(set(t for _,t in options))
 assert target==labels.variants[i] and len(options)==labels.possible[i]
 assert ' '.join(x+'→'+y for x,y in options)==labels.alternatives[i]
 feats.append(feat)
 checks.append(dict(pattern=r.pattern,prior=r.prior,first=r['first'],kind=r.kind,possible=len(options),variants=target,dependent=int(target>1),unsupported=int(r.prior not in {y for _,y in options}),flip_if_L=int(r.post!=r.prior) if r['first']=='left' else np.nan,corrected_if_L=int(r.delta) if r['first']=='left' else np.nan))
tab=pd.concat([cov,pd.DataFrame(checks)],axis=1)
assert tab.groupby('identity').agg({k:'nunique' for k in ['L','R','mode','pattern','pair_probability_sha','dependent','unsupported']}).max().max()==1
tab['representative']=~tab.identity.duplicated()
tab['job']=tab.groupby(['identity','mode'],sort=False).ngroup()
tab['history_job']=tab.groupby(['identity','mode','history_sha'],sort=False).ngroup()
tab['verified_prompt']=tab.prompt_proof!='uid_only'
save(tab,'states.csv')
save(tab[tab.representative][['job','row','uid','mode','platform','canonical','n','block','L','R','identity','prompt_proof','status','dependent','history_job']],'replay_plan.csv')
save(tab[~tab.history_job.duplicated()][['history_job','job','row','uid','mode','platform','canonical','n','block','L','R','identity','history_sha','prompt_proof','status']],'history_plan.csv')
save(tab[tab.representative].groupby(['mode','dependent','first']).agg(n=('uid','size'),tasks=('uid','nunique'),unstable=('flip_if_L','sum'),gain=('corrected_if_L','sum'),impossible=('unsupported','sum')).reset_index(),'labels.csv')
confidence=cov[['pL','pR','rankL','rankR','margin','masks','L','R']].copy()
confidence['distance']=cov.R-cov.L
s=pd.DataFrame(feats)
design={'decode':confidence,'syntax':s,'combined':pd.concat([confidence,s],axis=1)}
save(design['combined'],'features.csv')
Path('features.json').write_text(json.dumps({k:list(x) for k,x in design.items()},indent=2))
# Strict cross-quantizer and within-quantizer leave-one-task-out.
def fit(x,y,u):
 m=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1
 z=np.c_[np.clip((x-m)/sd,-6,6),np.ones(len(x))]
 w=1/u.map(u.value_counts()).values
 w=w/np.bincount(y,weights=w)[y]*.5
 def obj(b):
  r=z@b;pen=.10*b;pen[-1]=0
  return w@(np.logaddexp(0,r)-r*y)+.5*b@pen,z.T@(w*(expit(r)-y))+pen
 r=minimize(obj,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True)
 assert r.success
 return m,sd,r.x
def auc(y,x):
 y=y.astype(bool);a=y.sum();b=len(y)-a
 if not a*b:return np.nan
 return (rankdata(x)[y].sum()-a*(a+1)/2)/(a*b)
def perf(y,z):
 j=z>=.5
 return dict(auc=auc(y,z),accuracy=np.mean(j==y),balanced=(j[y==1].mean()+1-j[y==0].mean())/2,sensitivity=j[y==1].mean(),specificity=1-j[y==0].mean())
def metric(d,model,label,route,target):
 y=d[label].astype(int).values;x=d[model].values
 obs=perf(y,x);n=len(y)
 codes,ids=pd.factorize(d.uid)
 # Resample tasks with replacement on fixed held-out predictions. Tie-aware weighted AUC.
 levels,rank=np.unique(x,return_inverse=True)
 p=np.zeros((len(ids),len(levels)));q=p.copy()
 np.add.at(p,(codes,rank),y);np.add.at(q,(codes,rank),1-y)
 rng=np.random.default_rng(15601);boot=[]
 for i in range(10):
  mult=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),500)
  a,b=mult@p,mult@q
  den=a.sum(1)*b.sum(1);ok=den>0
  boot.extend(((a*(b.cumsum(1)-.5*b)).sum(1)[ok]/den[ok]).tolist())
 lo,hi=np.percentile(boot,[2.5,97.5])
 return dict(route=route,target=target,label=label,model=model,n=n,tasks=len(ids),pos=sum(y),neg=n-sum(y),neg_tasks=d.uid[y==0].nunique(),pos_tasks=d.uid[y==1].nunique(),**obs,lo=lo,hi=hi,nboot=len(boot))
def run():
 log=[];cfg=[];weights={};metrics=[]
 for label in ['dependent','flip_if_L']:
  z=tab[tab.representative&tab[label].notna()]
  for target in ['K','Q']:
   for route in ['transfer','within']:
    train=z[z['mode']==(target if route=='within' else ('Q' if target=='K' else 'K'))]
    d=z[z['mode']==target].copy();d['route']=route;d['label']=label
    d['constant']=1.
    for name in design:d[name]=np.nan
    for uid,test in d.groupby('uid'):
     a=train[train.uid!=uid];y=a[label].astype(int).values
     assert len(set(y))==2 and uid not in set(a.uid)
     for model,allx in design.items():
      m,sd,b=fit(allx.loc[a.index].values,y,a.uid)
      key='m'+str(len(cfg))
      weights[key+'_mean']=m;weights[key+'_sd']=sd;weights[key+'_beta']=b
      x=allx.loc[test.index].values
      d.loc[test.index,model]=expit(np.clip((x-m)/sd,-6,6)@b[:-1]+b[-1])
      cfg.append(dict(fit=key,model=model,route=route,label=label,source=a['mode'].iloc[0],target=target,heldout=uid,n=len(a),tasks=a.uid.nunique(),pos=y.sum(),neg=len(y)-y.sum(),rows=' '.join(map(str,a.index))))
    for model in ['constant',*design]:metrics.append(metric(d,model,label,route,target))
    log.append(d)
 save(pd.concat(log),'predictions.csv.gz');save(metrics,'metrics.csv');save(cfg,'folds.csv.gz')
 np.savez_compressed('baseline_weights.npz',**weights)
 Path('versions.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
 print('fits',len(cfg))
 print(pd.DataFrame(metrics).query("route=='transfer'")[['target','label','model','n','pos','neg','auc','lo','hi','balanced']].round(3).to_string(index=False))
if __name__=='__main__':run()

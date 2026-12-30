"""Replay the saved models and independently verify group splits, labels, and transfer AUC."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,subprocess,sys
D=Path(__file__).resolve().parent
os.chdir(D)
t=pd.read_csv('states.csv')
br=pd.read_csv('branches.csv.gz')
f=pd.read_csv('features.csv.gz')
fits=pd.read_csv('fits.csv')
p=pd.read_csv('scores.csv.gz',low_memory=False)
w=np.load('models.npz',allow_pickle=False)
info=json.loads(Path('runtime.json').read_text())
assert len(br)==3670 and len(t)==1944 and t.uid.nunique()==311
assert t.state.is_unique and br.groupby('state').pick.sum().eq(1).all()
assert np.array_equal(t.state,f.state)
assert (br['merge']==((br.first_equal_state>0)&(br.first_equal_state<br.masks))).all()
assert (br.early<=br['merge']).all() and (br.durable==br['merge']*br.final).all()
assert len(p)==fits.test.sum()
raw=pd.read_csv('all_branches_scored.csv.gz')
assert raw.query("subset=='all'").groupby('id').size().eq(12).all() and raw.id.nunique()==len(br)
split=pd.read_csv('splits.csv.gz')
assert split.groupby(['seed','uid']).fold.nunique().max()==1
assert set(info['features']).isdisjoint('kind source uid step target final early grade merge delta local third pa1 pb1 exact extra ref teacherA teacherB'.split())
v=(np.load('vectors.npy',allow_pickle=False).astype('uint32')*65536).view('float32')
v/=np.sqrt(np.sum(v*v,axis=3,keepdims=True))
H=np.concatenate([v.mean(1),np.abs(v[:,0]-v[:,1])],axis=1).reshape(len(v),-1)
X=f[info['features']].to_numpy(float)
groups=dict(tuple(p.groupby('tag')))
worst=0;total=0
for r in fits.itertuples():
 tr=w[r.tag+'_tr']
 assert len(tr)==r.train and len(np.unique(tr))==len(tr)
 z=t.iloc[tr]
 assert (r.src=='both' or z['mode'].eq(r.src).all()) and z[r.target].sum()==r.positive
 if r.subset=='hidden':assert z.hidden.all()
 if r.subset in ('Pure','Mixed'):assert z.kind.eq(r.subset).all()
 if r.target!='final':assert z.masks.gt(2).all()
 if r.fold!=-1:
  u=groups[r.tag]
  assert not set(u.uid)&set(z.uid)
  ix=u.idx.values
  assert np.array_equal(t.iloc[ix][r.target],u.y)
  assert len(ix)==r.test and (u.seed==r.seed).all()
 else:ix=tr[:4]
 scal=w[r.tag+'_s'];c=w[r.tag+'_c']
 assert np.allclose(c,X[tr,:len(c)].mean(0))
 a=np.clip((X[ix,:len(c)]-c)/scal,-5,5)
 for name in r.models:
  total+=1
  coef=w[r.tag+'_'+name]
  if name=='F':
   assert (f.slot.values[ix]>=0).all()
   y=(a[:,:26]/np.sqrt(26))@coef[:26]+H[f.slot.values[ix]]@coef[26:-1]+coef[-1]
   y=np.clip(y,.001,.999)
  else:
   if name=='D':a0=np.column_stack([a,.6*np.cos(a@w['R']+w['phase'])])
   else:a0=a[:,:dict(B=11,C=26,E=44)[name]]
   y=1/(1+np.exp(-(a0@coef[:-1]+coef[-1])))
  if r.target!='final':y[t.masks.values[ix]==2]=0
  assert np.isfinite(y).all()
  if r.fold!=-1:
   assert u[name].notna().all()
   worst=max(worst,float(abs(y-u[name].values).max()))
assert worst<1.e-5 and total==1188
print('model replay',total,worst,flush=True)
d=p.query("subset=='all' and target=='merge' and route=='cross'")
assert not d.duplicated(['idx','seed']).any() and len(d)==3*len(t)
assert d.src.ne(d['mode']).all()
a=t.assign(pred=d.groupby('idx').C.mean())
for row in pd.read_csv('primary.csv').query("route=='cross'").itertuples():
 g=a[(a['mode']==row.mode)&(a.kind==row.kind)&(a.masks>2)]
 weights=g.uid.map(g.uid.value_counts())
 s=g.assign(w=1/weights)
 l=s[s['merge']==1];r=s[s['merge']==0]
 diff=l.pred.values[:,None]-r.pred.values
 num=l.w.values@(np.sign(diff)*.5+.5)@r.w.values
 assert abs(row.auc-num/(l.w.sum()*r.w.sum()))<1e-10
 print(row.mode,row.kind,row.auc,flush=True)
assert len(pd.read_csv('tests.csv').query("family=='primary'"))==4
res=[]
for src in ('both','Q','K'):
 test=Path('demo.jsonl').read_bytes()
 d=subprocess.check_output([sys.executable,'-B','predict.py','--source',src],input=test)
 for rec in d.splitlines():
  r=json.loads(rec);assert len(r)==4 and all(0<=v<=1 for v in r.values());res.append(dict(source=src,**r))
pd.DataFrame(res).to_csv('demo_predictions.csv',index=False)
out=dict(verified=True,raw=len(br),distinct=len(t),uids=t.uid.nunique(),fits=total,scores=len(p),replay_max_error=worst,full=int(fits[fits.fold==-1].models.str.len().sum()),cli=len(res))
Path('validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)

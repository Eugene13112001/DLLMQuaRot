from pathlib import Path
import pandas as pd,numpy as np,gzip,orjson as js,os,hashlib
from scipy.stats import binomtest
os.chdir(Path(__file__).parent)
def read(k):return pd.read_csv('input/'+k,low_memory=False)
def save(x,k):x.to_csv('results/'+k+'.csv',index=False)
D=read('branches.csv.gz')
blocks={(x['key'],x['n']):x for x in map(js.loads,gzip.open('input/blocks.jsonl.gz'))}
assert len(D)==3586
def delayed(k,n,i,other):
 b=blocks[k,n];h,t,p,c,w,q=b['steps'][0]
 assert c==[i] and i!=other and w==[t[h.index(i)]]
 init=t[h.index(other)]
 for delta,(mask,tok,pr,ch,ww,qq) in enumerate(b['steps'][1:],1):
  if other in ch:
   nat=tok[mask.index(other)]
   return init,nat,ww[ch.index(other)],delta,pr[mask.index(other)]
 raise ValueError(k)
R=D[D.source.isin(['historical','H104','H94','secondary'])].copy()
for a,k,n,i,j in [('A','left','ln','A','B'),('B','right','rn','B','A')]:
 cols=[a+'_'+s for s in ['initial','natural','written','wait','final_p']]
 R[cols]=[delayed(getattr(r,k),getattr(r,n),getattr(r,i),getattr(r,j)) for r in R.itertuples()]
 assert R[a+'_natural'].equals(R[a+'_written'])
 R['revision_'+a]=(R[a+'_initial']!=R[a+'_natural']).astype(int)
R['group_rev']=R.revision_A*2+R.revision_B
R['pattern']=R.group_rev.map({0:'stable',1:'only_B',2:'only_A',3:'both'})
R['fix']=R.delta.eq(1).astype(int);R['loss']=R.delta.eq(-1).astype(int)
R['flip']=R.delta.abs()
R['any_rev']=R.group_rev.ne(0).astype(int)
R['B_free']=R.B_wait>0
R.to_csv('results/observed.csv.gz',index=False)
H=R.query("primary and source=='historical'").copy()
assert len(H)==1588
U=R[R.primary].copy();t=read('H94_cases.csv')
v=read('arms.csv');assert v.state_verified.all()
src=Path('input/h94_detail.csv')
if not src.exists():
 root=Path('../h106_offline')
 raw=(root/src.name).read_bytes()
 assert hashlib.sha256(raw).hexdigest()=={l[66:]:l[:64] for l in (root/'SHA256SUMS.txt').read_text().splitlines()}[src.name]
 src.write_bytes(raw)
q=read(src.name).set_index('fid').loc[t.fid]
t['history_exact']=q.identical_history.to_numpy()
assert t.history_exact.sum()==21
t['review_any']=t.fid.map(v.groupby('fid').review.any())
for k in 'ABCE':
 a=v[v.arm==k].set_index('fid').loc[t.fid]
 assert np.array_equal(a.score,t[k+'_score'])
for a,k in [('A','E'),('B','C')]:
 t['revision_'+a]=t[k+'_forced'].astype(int)
 d=t[t['revision_'+a]==0]
 assert d[a+'_score'].equals(d[k+'_score'])
 e=R[R.source=='H94'].set_index('fid').loc[t.fid]
 assert np.array_equal(e['revision_'+a],t['revision_'+a])
t['pattern']=(2*t.revision_A+t.revision_B).map({0:'stable',1:'only_B',2:'only_A',3:'both'})
t['B_C']=t.B_score-t.C_score
t['A_E']=t.A_score-t.E_score
assert (t.interaction==t.B_C-t.A_E).all()
t['risk']=t.within_high
save(t,'quartets')
z=[]
for name,d in [('historical',H),('historical_single',H[H.single.eq(1)]),('historical_free128',H[H.free.ge(128)]),('H94',t),('H104',U[U.source=='H104']),('secondary',U[U.source=='secondary'])]:
 for ref,x in [('all',d),('BF_B',d[d.ref=='B']),('BF_A',d[d.ref=='A'])]:
  for mode,y in [('all',x),*x.groupby('mode')]:
   for kind,g in [('all',y),*y.groupby('kind')]:
    for pat,l in [('all',g),*g.groupby('pattern')]:
     if l.empty:continue
     z.append(dict(sample=name,ref=ref,mode=mode,kind=kind,pattern=pat,n=len(l),tasks=l.uid.nunique(),revised_in_A=l.revision_A.sum(),revised_in_B=l.revision_B.sum(),valid128=l.persist128.count(),diverge=l.persist128.sum(),graded=l.delta.count(),fix=(l.delta==1).sum(),loss=(l.delta==-1).sum(),net=l.delta.sum()))
save(pd.DataFrame(z),'outcomes')
rng=np.random.default_rng(123097);rows=[];details=[];boots={}
def test(family,name,metric,x):
 x=x.dropna();a=x.values.astype(float);nz=a[abs(a)>1e-10];m=len(nz);n=len(a)
 label='t%03d'%len(rows);p=lo=hi=np.nan
 if n:
  details.append(pd.DataFrame(dict(test=label,uid=x.index,value=a)))
 if n>=2:
  if m<=17:
   signs=2*((np.arange(2**m)[:,None]>>np.arange(m))&1)-1
   p=np.mean(abs(signs@nz)>=abs(nz.sum())-1e-10)
  else:
   p=(1+sum((np.abs((2*rng.integers(2,size=(2500,m),dtype='i1')-1)@nz)>=abs(nz.sum())-1e-10).sum() for _ in range(20)))/50001
  draws=rng.choice(a,(10000,n)).mean(1);lo,hi=np.quantile(draws,[.025,.975]);boots[label]=draws.astype('f')
 rows.append(dict(test=label,family=family,scope=name,metric=metric,n=n,positive=sum(nz>0),negative=sum(nz<0),effect=x.mean(),lo=lo,hi=hi,p=p))
def contrast(d,y,x):
 a=d.groupby(['uid',x])[y].mean().unstack().reindex(columns=[0,1])
 return (a[1]-a[0]).dropna()
# Revisions on B concern the initially leading position A. Group membership is post-treatment.
for name,d in [('all',H),('BF_B',H[H.ref=='B']),('BF_B_clean',H[(H.ref=='B')&H.clean.eq(1)]),('BF_B_free128',H[(H.ref=='B')&H.free.ge(128)])]:
 for mode,y in [('all',d),*d.groupby('mode')]:
  for kind,g in [('all',y),*y.groupby('kind')]:
   if kind=='unknown':continue
   for x in ['revision_B','revision_A','any_rev']:
    for met in ['persist128','flip','delta']:
     test('history_main' if name=='BF_B' and x=='revision_B' and mode!='all' and kind!='all' else 'history_extra',name+'_'+mode+'_'+kind,x+'_'+met,contrast(g,met,x))
   test('history_extra',name+'_'+mode+'_'+kind,'risk_rev_B',contrast(g,'revision_B','within_high'))
subs={'all':t,'BF_B':t[t.ref=='B'],'Pure_B':t[(t.ref=='B')&(t.kind=='Pure')],'Mixed_B':t[(t.ref=='B')&(t.kind=='Mixed')],'full_path':t[t.history_exact],'auto':t[~t.review_any],'EOS':t[t.all_eos],'prior0':t[(t.prior0==0)&(t.prior1==0)],'focus122':t[t.focus],'revision_B':t[t.revision_B==1],'revision_A':t[t.revision_A==1]}
for lab in ['Pure_B','BF_B','all']:
 for sub,f in [('history',t.history_exact),('risk_high',t.risk==1),('risk_low',t.risk==0),('auto',~t.review_any),('EOS',t.all_eos)]:
  subs[lab+'_'+sub]=subs[lab].loc[subs[lab].index.intersection(t[f].index)]
s=[]
for name,d in subs.items():
 for mode,l in [('all',d),*d.groupby('mode')]:
  dd=dict(scope=name,mode=mode,n=len(l),tasks=l.uid.nunique(),rev_A=l.revision_A.sum(),rev_B=l.revision_B.sum())
  for arm in 'ABCE':dd[arm]=l[arm+'_score'].sum()
  for met in ['delta','both_preserved','B_C','A_E','interaction']:
   dd[met+'_wins']=(l[met]>0).sum();dd[met+'_loss']=(l[met]<0).sum();dd[met+'_net']=l[met].sum()
   test('mechanism' if name in ['all','BF_B','Pure_B'] and mode=='all' and met in ['B_C','A_E','interaction'] else 'sensitivity',name+'_'+mode,met,l.groupby('uid')[met].mean())
  s.append(dd)
s=pd.DataFrame(s);save(s,'controlled')
r=pd.DataFrame(rows)
def holm(p):
 x=p.fillna(1).sort_values()
 return (x*np.arange(len(x),0,-1)).cummax().clip(upper=1).where(p.notna())
for fam,u in r.groupby('family'):r.loc[u.index,'holm']=holm(u.p)
r['holm_all']=holm(r.p)
save(r,'tests');save(pd.concat(details),'per_task')
np.savez_compressed('results/bootstrap.npz',**boots)
print(s[s.scope.isin(['all','BF_B','Pure_B','Mixed_B','full_path'])].iloc[:,:9].to_string(index=False))
print(r[r.family.isin(['mechanism','history_main'])].round(5).to_string(index=False))

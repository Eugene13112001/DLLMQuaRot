from features import *
from tokenizers import Tokenizer
from scipy.stats import binomtest
def groups(d):
 for key,q in [('all',d),*d.groupby('mode')]:
  for name,v in [('all',q),*q.groupby('kind')]:
   yield key,name,v
def signrate(x):
 n=(x!=0).sum();p=(x>0).sum()
 return dict(tasks=len(x),plus=p,minus=n-p,p=binomtest(p,n).pvalue if n else 1)
def main():
 d,t=load('obs');pair,b=load('pair')
 m=np.load('memory.npz');text=np.load('text.npz')
 vocab=Tokenizer.from_file(str(src(150,'tokenizer.json')))
 cache={}
 def dec(t):
  if t not in cache:cache[t]=vocab.decode([int(t)],skip_special_tokens=False)
  return cache[t]
 def typ(i):
  s=dec(i).strip()
  return 'space' if not s else 'digit' if s.isdigit() else 'word' if s.isalpha() else 'other'
 a=d[['uid','key','n','mode','src','kind','early','changed','at1','final','bl','domain']].copy()
 for name,x,y in [('token',d.tokL,d.tokR),('prob',d.ptL,d.ptR),('side',d.L,d.R)]:
  a[name]=np.where(d.right_first,x,y)
 a['type']=a.token.map(typ);a['band']=np.floor(a.prob*10)
 a['available']=t.prior.astype(int)
 a['repeat']=np.where(d.right_first,t.L_copies,t.R_copies).astype(int)
 a['future_count']=0
 for key,g in a.groupby('key'):
  mat=m[key];ind=g.index
  q=mat[:,4].astype(int)
  from collections import defaultdict
  loc=defaultdict(list)
  for i,val in enumerate(q):loc[val].append(i)
  a.loc[ind,'future_count']=[np.searchsorted(loc[y],c) for y,c in zip(g.at1,g.available)]
  assert np.array_equal([np.searchsorted(loc[y],c) for y,c in zip(g.token,g.available)],g['repeat'])
  for l in layers:
   for s in 'LR':
    jj=t.loc[ind,s+'_index'+str(l)].dropna()
    k=jj.values.astype(int);n=jj.index
    assert (mat[k,0]<a.loc[n,'bl']).all() and (mat[k,2]<a.loc[n,'n']).all()
    assert np.array_equal(mat[k,4],t.loc[n,s+'_id'+str(l)])
    assert np.array_equal(mat[k,0]+mat[k,1],t.loc[n,s+'_pos'+str(l)])
 lookup={};tests=[];bands=[];details=[];ctrl=[]
 for l in layers:
  def choose(k):return np.where(d.right_first,t['L_'+k+str(l)],t['R_'+k+str(l)])
  a['ref']=choose('id')
  a['matched']=choose('match')
  a['refpos']=choose('pos')
  a['same_step']=choose('written')
  a['near']=choose('sim')
  a['ref_text']=a.ref.fillna(-1).map(lambda j:dec(j) if j>=0 else '')
  lookup[l]=a[['ref','matched','refpos','same_step','near']].add_suffix(str(l)).copy()
  for mode,kind,g in groups(a[a.available>0]):
   ix=dict(layer=l,mode=mode,kind=kind)
   for filt,x in [('all',g),('content',g[g.type.isin(['word','digit'])]),('exact',g[g.same_step==1])]:
    if not len(x):continue
    for target in ['token','at1_changed']:
     y=x if target=='token' else x[(x.early==1)&(x.matched==0)]
     if not len(y):continue
     value=(y.ref==y.token) if target=='token' else (y.ref==y.at1)
     expected=y['repeat']/y.available if target=='token' else y.future_count/(y.available-y['repeat'])
     assert expected.notna().all()
     delta=(value-expected).groupby(y.uid).mean()
     tests.append(dict(**ix,subset=filt,target=target,n=len(y),found=value.sum(),rate=value.mean(),chance=expected.mean(),task_delta=delta.mean(),**signrate(np.sign(delta.round(10)))))
   for flag,y in g.groupby('matched'):
    bands.append(dict(**ix,matched=flag,n=len(y),early=y.early.mean(),changed=y.changed.mean(),prob=y.prob.mean()))
   # Compare within trace for a repeated candidate token ID and similar confidence.
   for name,cols in [('class',['key','band','type']),('token',['key','band','token'])]:
    v=g[(g['repeat']>0)&(g['repeat']<g.available)]
    f=v.groupby(cols+['matched']).early.mean().unstack()
    if not {0,1}<=set(f):continue
    delta=(f[1]-f[0]).dropna()
    if not len(delta):continue
    diff=delta.groupby(level='key').mean()
    diff=diff.groupby(diff.index.map(dict(zip(v.key,v.uid)))).mean()
    ctrl.append(dict(**ix,match=name,strata=len(delta),delta=diff.mean(),**signrate(np.sign(diff.round(10)))))
  for counts,x in pair.groupby('key'):
   ps=text[counts];vals={int(j):int(k) for j,k in ps}
   for r in x.itertuples():
    for s in 'LR':
     row=b.loc[r.Index];p=row[s+'_pos'+str(l)]
     if not np.isfinite(p):continue
     p=int(p);i=int(row[s+'_id'+str(l)])
     assert p<r.bl and vals[p]==i
     def words(a,b1):return vocab.decode([vals[h] for h in range(a,b1) if h in vals],skip_special_tokens=False)
     details.append(dict(id=r.id,uid=r.uid,mode=r.mode,kind=r.kind,side=s,layer=l,current=r.bl+getattr(r,s),forecast=dec(getattr(r,'tok'+s)),p=getattr(r,'pt'+s),mutual=r.mutual,changed=getattr(r,s+'early'),written=getattr(r,s+'flip'),previous=p,lag=(r.bl-p+31)//32,token=dec(i),match=int(i==getattr(r,'tok'+s)),sim=row[s+'_sim'+str(l)],before=words(p-13,p),after=words(p+1,min(r.bl,p+14)),visible=r.visible))
 save(pd.concat([a.iloc[:,:a.columns.get_loc('ref')],*lookup.values()],axis=1),'retrieval.csv.gz')
 save(details,'examples.csv.gz')
 f=pair.set_index('id')
 ids={int(f.loc[r['id'],r['side']+'next_id']) for r in details}
 Path('next.json').write_text(json.dumps({i:vocab.decode([i],skip_special_tokens=False) for i in ids},ensure_ascii=False),encoding='utf8')
 save(adjust(pd.DataFrame(tests),['target','subset']),'retrieval_tests.csv')
 save(adjust(pd.DataFrame(ctrl),['match']),'matched.csv');save(bands,'groups.csv')
 save([dict(id=j,text=v) for j,v in cache.items()],'vocab.csv.gz')
 Path('support_sources.json').write_text(json.dumps(refs,indent=2))
 print(get('retrieval_tests.csv').query('mode=="all" and kind=="all" and subset=="all"').round(5).to_string(index=False))
if __name__=='__main__':main()

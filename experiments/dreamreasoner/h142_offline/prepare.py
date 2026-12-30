"""Use only the initial mask, forecasts and candidate coordinates for features."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,gzip,hashlib,orjson
D=Path(__file__).resolve().parent
os.chdir(D)
def sha(x):return hashlib.sha256(x).hexdigest()
hashes={}
def file(num,key):
 r=D.parent/f'h{num}_offline';f=r/key
 h=sha(f.read_bytes())
 assert h==dict((s[66:],s[:64]) for s in (r/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines())[key]
 hashes[str(num)+'/'+key]=h
 return f
def rd(n,k):return pd.read_csv(file(n,k),low_memory=False)
def initial(z,a,b):
 h,t,p=z[:3]
 i=h.index(a);j=h.index(b)
 x,y=p[i],p[j];r=[k for k in range(len(h)) if k not in (i,j)]
 scores=sorted([p[k] for k in r],reverse=True)+[0.,0.]
 lo=min(x,y);hi=max(x,y);d=abs(a-b)
 others=[t[k] for k in r]
 return dict(minp=lo,maxp=hi,gap=abs(x-y),tie=float(x==y),distance=np.log(d),adj=float(d==1),same=float(t[i]==t[j]),
    left=min(a,b)/31,right=max(a,b)/31,edge=float(a==0 or b==0),masks=len(h),
    p3=scores[0],margin=lo-scores[0],p4=scores[1],outside=float(scores[0]>lo),near=sum(p[k]>=lo-.025 for k in r),
    above=sum(p[k]>lo for k in r),meanp=np.mean(p),stdp=np.std(p),repeated=1-len(set(t))/len(t),
    copies=sum(v==t[i] or v==t[j] for v in others),between=sum(min(a,b)<h[k]<max(a,b) for k in r),
    close=sum(min(abs(h[k]-a),abs(h[k]-b))==1 for k in r),
    samenear=float(t[i]==t[j] and d==1),weakclose=(1-lo)/(1+d),logm=np.log(len(h)))
def geom(v):
 x=(v.astype(np.uint32)<<16).view('f').astype(float)
 length=np.linalg.norm(x,axis=3)
 assert np.isfinite(length).all() and (length>0).all()
 x/=length[...,None]
 out={}
 for i,l in enumerate([8,17,26,35]):
  out['cos'+str(l)]=(x[:,0,i]*x[:,1,i]).sum(1)
  z=np.log(length[:,:,i])
  out['norm'+str(l)]=z.mean(1)
  out['diff'+str(l)]=abs(z[:,0]-z[:,1])
  if i:
   dot=(x[:,:,i]*x[:,:,i-1]).sum(2)
   out['shift'+str(l)]=dot.mean(1)
   out['spread'+str(l)]=abs(dot[:,0]-dot[:,1])
 return pd.DataFrame(out)
def build():
 t=rd(141,'forks.csv.gz')
 m=rd(141,'merge_events.csv.gz')
 t=t.merge(m[['id','after_two','at_two_left','at_two_right','partial_merge','first_equal_state']],on='id',validate='1:1').set_index('id')
 rows={}
 for i,x,y in map(orjson.loads,gzip.open(file(137,'blocks.jsonl.gz'))):
  assert x[0][:3]==y[0][:3]
  r=t.loc[i];a,b=int(r.A),int(r.B)
  f=initial(x[0],a,b)
  assert f['same']==r.same and abs(f['minp']-min(r.pa,r.pb))<1e-8
  if r.state in rows:assert rows[r.state]==f
  rows[r.state]=f
 features=pd.DataFrame.from_dict(rows,orient='index').rename_axis('state')
 assert len(rows)==1944
 t['early']=((t.after_two=='agreed')&(t.at_two_left<t.masks)).astype(int)
 t['merge']=t.partial_merge
 t['final']=1-t.local
 t['durable']=t['merge']*t.final
 assert (t.early<=t['merge']).all()
 assert not t.loc[t.masks==2,'merge'].any()
 hh=rd(130,'dataset.csv.gz')
 u=rd(132,'pairs.csv')
 v=np.load(file(130,'pairs_bf16.npy'),allow_pickle=False)[hh.slot.to_numpy()]
 w=np.load(file(132,'pairs.npy'),allow_pickle=False)
 assert w.shape==(745,2,4,4096)
 assert all(sha(arr.tobytes())==dig for arr,dig in zip(w,u.sha))
 assert np.array_equal(v[hh.top2],w[:476])
 old=t.loc[hh.id].reset_index()
 add=t[t.row>=476].sort_values('row').reset_index()
 for l,r in [(old,hh),(add,u.iloc[476:].reset_index(drop=True))]:
  for k in ['uid','mode','kind','A','B','bl','step','masks']:assert np.array_equal(l[k],r[k]),k
  for k,q in [('pa','a_p0'),('pb','b_p0'),('a_initial','a0'),('b_initial','b0')]:assert np.allclose(l[k],r[q]),k
 raw=np.concatenate([v,w[476:]])
 states=pd.concat([old,add]).state.to_list()
 assert len(states)==841 and len(set(states))==841
 z=geom(raw);z.index=states
 features=features.join(z)
 features['slot']=pd.Series(range(len(states)),index=states).reindex(features.index).fillna(-1).astype(int)
 features.to_csv('features.csv.gz',float_format='%.16g')
 np.save('vectors.npy',raw,allow_pickle=False)
 features['index']=np.arange(len(features))
 t['idx']=t.state.map(features['index'])
 t['domain']=t.uid.str.split('/').str[0]
 t['hidden']=t.state.isin(states)
 t['isolated']=t.exact.eq(1)&t.extra.eq(0)
 t['leader']=t.ref.eq('B')
 t['ambiguous']=t.groupby('state')['merge'].transform('nunique')>1
 t['amb_final']=t.groupby('state').final.transform('nunique')>1
 t['top_two']=t.state.map(features.outside).eq(0)
 keep='idx state uid mode kind source domain bl step A B masks pick exact extra isolated ref leader top_two hidden ambiguous amb_final early merge final durable after_two first_equal_state delta'.split()
 t[keep].to_csv('branches.csv.gz')
 s=t[t.pick].sort_values('idx')[keep].reset_index()
 assert np.array_equal(s.state,features.index)
 s.to_csv('states.csv',index=False)
 out=[]
 for label,q in [('all',s),('possible',s[s.masks>2]),('hidden',s[s.hidden]),('leader',s[s.leader]),('isolated',s[s.isolated])]:
  for (m,k),g in q.groupby(['mode','kind']):
   out.append(dict(sample=label,mode=m,kind=k,n=len(g),tasks=g.uid.nunique(),**g[['early','merge','final','durable','ambiguous','amb_final']].sum().to_dict()))
 pd.DataFrame(out).to_csv('coverage.csv',index=False)
 Path('input.json').write_text(json.dumps(dict(hashes=hashes,features=features.columns[:-2].to_list(),raw=len(t),uids=s.uid.nunique()),indent=2))
 print(pd.DataFrame(out).head(10).to_string(index=False))
if __name__=='__main__':build()

from domain import *
S=['Q','K','both'];C='ABCDEF'
code=a['ds']=='code'
for tag,path,ck,nk in [('h70','predictions.csv.gz','../H70_local/weights',6),('domain','domain.csv.gz','weights',2)]:
 expected=np.full((3,6,len(a)),np.nan);mix=np.full((3,len(a)),np.nan)
 with gzip.open(path,'rt') as h:
  for s,k,c,e,p,b in list(csv.reader(h))[1:]:
   i=int(e);j=S.index(s);r=C.index(c)
   assert int(k)==(int(code[i]) if nk==2 else f[i]) and np.isnan(expected[j,r,i])
   expected[j,r,i]=float(p)
   if b:mix[j,i]=float(b)
 assert np.isfinite(expected).all() and np.isfinite(mix).all()
 train={}
 for k in range(nk):
  for j,s in enumerate(S):
   tr=np.flatnonzero(g&(f!=5)&((code==(k==0)) if nk==2 else (f!=k))&((s=='both')|(m==s)))
   te=np.flatnonzero((code!=(k==0)) if nk==2 else f==k)
   assert not set(u[tr])&set(u[te])
   key=f'{s}_{k}'
   train[key+'_ix']=tr
   for r,c in enumerate(C):
    data=t.load(Path(ck)/f'{key}_{c}.pt',map_location='cpu',weights_only=True)
    net=create(c);net.load_state_dict(data['state']);net.eval()
    assert set(data['train_ids'])==set(u[tr])
    with t.no_grad():
     def score(ix):return net(((inputs[c][ix]-data['mu'])/data['sd']).clamp(-6,6)).sigmoid().numpy()
     v=score(te)
     assert np.allclose(v[:,0],expected[j,r,te],atol=1e-6,rtol=0)
     if c=='F':assert np.allclose(v[:,1],mix[j,te],atol=1e-6,rtol=0)
     train[key+'_'+c]=score(tr)
  print(tag,k,'verified',flush=True)
 np.savez_compressed(tag+'.npz',pred=expected,mix=mix,**train)

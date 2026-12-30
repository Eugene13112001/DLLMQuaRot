from measure import *
# Similarity changes after removing the position's own initial direction.
d=get('pairs.csv.gz')
v=(np.load('vectors.npy').astype('uint32')<<16).view('f').astype(float)
v/=np.linalg.norm(v,axis=-1,keepdims=True)
dot=lambda a,b:np.einsum('ij,ij->i',a,b)
features={'id':d.id}
rows=[]
for j,(lo,hi) in enumerate([(8,17),(17,26),(26,35),(8,35)]):
 a,b=(j,j+1) if j<3 else (0,3)
 for t,side in enumerate('LR'):
  u,h,r=v[:,t,a],v[:,t,b],v[:,1-t,a]
  self0=dot(u,h);sim=dot(u,r)
  assert np.max(abs(sim))<1 and np.max(abs(self0))<1
  features[f'{side}_{lo}_{hi}']=(dot(h,r)-self0*sim)/np.sqrt((1-self0**2)*(1-sim**2))
 for name,s in slices(d):
  ix=s.index
  change=features[f'L_{lo}_{hi}'][ix]-features[f'R_{lo}_{hi}'][ix]
  for label,effect in [('flip',s.dir1),('write',s.dirW),('dp',np.sign(s.Ldp-s.Rdp))]:
   ok=effect!=0;y=effect[ok].values
   if len(y)==0:continue
   hit=np.sign(change[ok])*y
   rows.append(dict(group=name,layers=f'{lo}-{hi}',endpoint=label,always_left=(y==1).sum(),**sign(s.uid[ok],hit)))
save(features,'alignment.csv')
tab=adjust(pd.DataFrame(rows),'endpoint')
save(tab,'alignment_tests.csv')
print(tab.query('group=="all"').round(5).to_string(index=False))

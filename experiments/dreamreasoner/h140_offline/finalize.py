"""Rebuild all scalar scores from saved coefficients, including pre-zero prompt offsets."""
from scan import *
a=pd.read_csv('unlinked.csv.gz')
models=np.load('axes.npz')
assert ((a.block<0)&(a.gate==1)).sum()==0
count=0
for fold,df in a.groupby('fold'):
 for l in L:
  for m in ['both','Q','K']:
   key=m+'_base'+str(l)
   score=controls(df,l)@models[f'{fold}_{m}_{l}_w']
   pos=df.block.ge(0)
   assert np.allclose(df.loc[pos,key],score[pos],atol=1e-8)
   count+=df[key].isna().sum()
   a.loc[df.index,key]=score
assert np.isfinite(a.filter(regex='_(dir|base)').values).all()
print('Non-gate prompt offsets clipped at zero:', (a.block<0).sum(),'scalar scores repaired',count)
df=align(a);save(df,'events.csv.gz')
print(df.groupby(['src','mode','kind'])[['signature','prefix','edit']].sum())

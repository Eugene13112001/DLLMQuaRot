from common import *
import common,zipfile,hashlib
R=common.R=read('events');u=col('uid',str);m=col('mode',str);p=dict(np.load('predictions.npz'));a=[]
assert np.allclose(col('change')/col('remaining'),col('rate'))
for test in ['Q','K']:
 for t in np.unique(u[m==test]):
  j=(u==t)&(m==test)&(col('left')>=8)
  y=col('rate')>=.5
  if len(np.unique(y[j]))<2:continue
  r=dict(mode=test,uid=t,n=j.sum())
  for key in ['base','full']:r[key]=auc(y[j],p['spread_'+key+'_all'][j])
  a.append(r)
 b=[r['full']-r['base'] for r in a if r['mode']==test];print(test,len(b),np.mean(b),sum(x>0 for x in b))
save('sensitivity',a)
print(set(r['uid'] for r in read('../H68_local/tasks'))-set(u))
print(len(set(u)&set(r['uid'] for r in read('../H79_local/pairs'))))
z=Path.home()/'Downloads/H80_hidden.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for x in Path('.').iterdir():
  if x.is_file():f.write(x)
with zipfile.ZipFile(z) as f:assert f.testzip() is None
print(z,z.stat().st_size)

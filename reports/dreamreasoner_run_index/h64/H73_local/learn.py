import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np, torch as t, torch.nn as nn,json,csv,time,sys
O=Path(__file__).resolve().parent
os.chdir(O)
t.set_num_threads(3);t.use_deterministic_algorithms(True)
a=np.genfromtxt('events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];g=a['group']=='gate';m=a['mode'];y=a['second'];stable=a['label']=='stable'
fold=json.load(open('folds.json'));f=np.array([fold[v] for v in u]);code=a['ds']=='code'
assert np.all((f==5)==(a['split']=='val')) and len(a)==13830
C='ABCDEF'
def plans():
 for run in ['main','code','math']+[f'cv{i}' for i in range(5)]:
  tr0=f!=5
  if run=='main':te=f==5
  elif run in ('code','math'):
   te=code==(run=='math');tr0&=~te
  else:te=f==int(run[-1]);tr0&=~te
  for s in ['Q','K','both']:
   tr=np.flatnonzero(g&tr0&((s=='both')|(m==s)))
   assert not set(u[tr])&set(u[te])
   yield run,s,tr,np.flatnonzero(te)
def features():
 v=t.from_numpy(np.load('../H70_local/candidates.npy',mmap_mode='c')).view(t.bfloat16)
 h=t.zeros(len(a),2,4096)
 for i in range(4):
  b=v[:,i].float();h+=b/b.square().mean(-1,True).add_(1e-8).sqrt_()/4
 z=t.tensor(np.column_stack([a[k] for k in a.dtype.names[14:]]),dtype=t.float32)
 z[:,6].clamp_(max=.1)
 return h,z
def norm(h,z,tr):
 x=h[tr].flatten(0,1);w=z[tr]
 return (x.mean(0),x.std(0).clamp_min(.01),w.mean(0),w.std(0).clamp_min(.0001))
def apply(h,z,ix,n):
 mu,sd,mz,sz=n
 x=((h[ix]-mu)/sd).clamp_(-6,6)
 return x[:,1]-x[:,0],x.flatten(0,1),((z[ix]-mz)/sz).clamp_(-6,6)
class Rank(nn.Module):
 def __init__(self,c):
  super().__init__();self.c=c
  if c=='A':self.enc=nn.Linear(4096,1)
  else:
   self.enc=nn.Linear(4096,4)
   self.out=nn.Linear(dict(B=4,C=8,D=4,E=18,F=18)[c],1,bias=c!='D')
 def forward(self,d,x,z):
  c=self.c
  if c=='A':return self.enc(d).flatten()
  if c in 'CD':
   b=self.enc(x).tanh().view(-1,2,4)
   if c=='D':return self.out(b[:,1]-b[:,0]).flatten()
   v=b.flatten(1)
  else:
   v=self.enc(d).tanh()
   if c in 'EF':v=t.cat((v,z),1)
  return self.out(v).flatten()
def train():
 assert 'ALL VERIFIED' in Path('audit.log').read_text()
 print(sys.version,t.__version__,np.__version__)
 start=time.time();h,z=features();Path('runs').mkdir(exist_ok=True)
 for j,(run,s,tr,te) in enumerate(plans(),1):
  dst=Path('runs')/f'{run}_{s}.pt'
  if dst.exists():continue
  n=norm(h,z,tr);A=apply(h,z,tr,n);B=apply(h,z,te,n)
  _,ix,cnt=np.unique(u[tr],return_inverse=True,return_counts=True)
  yy=t.tensor(y[tr],dtype=t.float32)
  wt=t.tensor((stable[tr]|(y[tr]==1))/cnt[ix],dtype=t.float32);wt/=wt.mean()
  pack=dict(norm=n,train=t.tensor(tr),test=t.tensor(te),models={})
  for seed in [7201,7202,7203]:
   for i,c in enumerate(C):
    t.manual_seed(seed*10+min(i,4))
    net=Rank(c)
    opt=t.optim.Adam(net.parameters(),lr=.00065 if c=='A' else .001)
    if c!='A':opt=t.optim.Adam([dict(params=net.enc.parameters(),lr=.0006),dict(params=net.out.parameters(),lr=.045)])
    losses=[]
    for ep in range(10):
     opt.zero_grad(set_to_none=True)
     loss=(nn.functional.binary_cross_entropy_with_logits(net(*A),yy,reduction='none')*wt*(2-yy if c=='F' else 1)).mean()
     loss=loss+(1.0 if c=='A' else .05)*net.enc.weight.square().sum()
     loss.backward();opt.step();losses.append(loss.item())
    with t.no_grad():
     pt=net(*A).sigmoid();pr=net(*B).sigmoid()
    assert t.isfinite(pt).all() and t.isfinite(pr).all()
    pack['models'][f'{seed}_{c}']=dict(state=net.state_dict(),losses=losses,train=pt,test=pr)
  t.save(pack,dst.with_suffix('.tmp'));dst.with_suffix('.tmp').replace(dst)
  print(j,run,s,len(tr),len(te),round(time.time()-start,1),flush=True)
  del A,B
if __name__=='__main__':train()

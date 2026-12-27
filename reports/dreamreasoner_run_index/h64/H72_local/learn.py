import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np, torch as t, torch.nn as nn,json,csv,gzip,time,sys
from pathlib import Path
O=Path(__file__).resolve().parent
os.chdir(O)
t.set_num_threads(2)
t.use_deterministic_algorithms(True)
a=np.genfromtxt('events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];g=a['group']=='gate';m=a['mode'];y=a['second'];stable=a['label']=='stable'
fold=json.load(open('folds.json'));f=np.array([fold[v] for v in u])
assert np.all((f==5)==(a['split']=='val')) and len(a)==13830
x=t.from_numpy(np.load('../H70_local/candidates.npy',mmap_mode='c')).view(t.bfloat16).float()
x/=x.square().mean(-1,True).add_(1e-8).sqrt_()
diff=x[:,:,1]-x[:,:,0]
z=t.tensor(np.column_stack([a[k] for k in a.dtype.names[14:]]),dtype=t.float32)
z[:,6].clamp_(max=.1)
assert a.dtype.names[14]=='gap'
inputs=dict(A=z,B=z,C=x[:,-1].flatten(1),D=diff[:,-1],E=diff,F=t.cat([diff[:,-1],z],1))
class Fusion(nn.Module):
 def __init__(self):
  super().__init__();self.mix=nn.Parameter(t.zeros(4));self.net=mlp(4096,1)
 def forward(self,b):return self.net((b*self.mix.softmax(0)[None,:,None]).sum(1))
def mlp(n,o):return nn.Sequential(nn.Linear(n,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,o))
def create(c):
 n=inputs[c].shape[1]
 if c=='E':return Fusion()
 if c=='A':return nn.Linear(n,1)
 return mlp(n,2 if c=='F' else 1)

C='ABCDEF'
seeds=[7201,7202,7203]
def plans():
 code=sorted(set(u[(f!=5)&(a['ds']=='code')].tolist()))
 math=sorted(set(u[(f!=5)&(a['ds']!='code')].tolist()))
 assert (len(code),len(math))==(13,10)
 for seed in seeds:
  rng=np.random.default_rng(seed)
  l=rng.permutation(code).tolist();r=rng.permutation(math).tolist()
  if 'math013' in r[:4]:r[r.index('math013')],r[-1]=r[-1],'math013'
  ids=[v for pair in zip(l,r) for v in pair]+l[len(r):]
  for task,pool,sizes in [('main',ids,[4,8,12,16,20,23]),('code',l,[4,8,13]),('math',r,[4,8,10])]:
   for n in sizes:
    for s in ['Q','K','both']:
     yield seed,task,n,pool[:n],s
def run():
 start=time.time()
 Path('runs').mkdir(exist_ok=True)
 print(t.__version__,np.__version__,sys.version)
 for count,(seed,task,n,ids0,s) in enumerate(plans(),1):
    tr=np.flatnonzero(g&np.isin(u,ids0)&((s=='both')|(m==s)))
    te=np.flatnonzero((f==5) if task=='main' else ((a['ds']=='code')==(task=='math')))
    assert not set(u[tr])&set(u[te])
    name=f'{task}_{seed}_{n}_{s}'
    dst=Path('runs')/(name+'.pt')
    if dst.exists():continue
    pack=dict(ids=ids0,train=t.tensor(tr),test=t.tensor(te),models={})
    _,ids,cnt=np.unique(u[tr],return_inverse=True,return_counts=True)
    wt=t.tensor(1/cnt[ids],dtype=t.float32);wt/=wt.mean()
    yn=t.tensor(y[tr],dtype=t.float32);active=t.tensor(stable[tr]|(y[tr]==1))
    ym=t.tensor(a['label'][tr]=='mixed',dtype=t.float32)
    for i,c in enumerate('ABCDEF'):
     t.manual_seed(seed*10+i)
     losses=[];net=create(c);v=inputs[c];A=v[tr];B=v[te]
     mu=A.mean(0);sd=A.std(0).clamp_min(.0001)
     A=((A-mu)/sd).clamp_(-6,6);B=((B-mu)/sd).clamp_(-6,6)
     bce=nn.BCEWithLogitsLoss(reduction='none')
     opt=t.optim.AdamW(net.parameters(),lr=.04 if c=='A' else .003 if c=='B' else .0005,weight_decay=.03)
     for ep in range(24 if c=='A' else 12 if c=='B' else 5):
      loss=0
      for b in t.randperm(len(tr)).split(256):
       p=net(A[b]);l=bce(p[:,0],yn[b])*active[b]
       if c=='F':l=l+.3*bce(p[:,1],ym[b])
       L=(l*wt[b]).mean();opt.zero_grad();L.backward();opt.step();loss+=L.item()*len(b)
      losses.append(loss/len(tr))

     net.eval()
     with t.no_grad():
      pr=net(B).sigmoid();pt=net(A).sigmoid()
     assert t.isfinite(pr).all() and t.isfinite(pt).all()
     pack['models'][c]=dict(state=net.state_dict(),mu=mu,sd=sd,losses=losses,train=pt,test=pr)
     del A,B
    t.save(pack,dst.with_suffix('.tmp'));dst.with_suffix('.tmp').replace(dst)
    print(count,name,len(tr),len(te),round(time.time()-start,1),flush=True)
if __name__=='__main__':run()

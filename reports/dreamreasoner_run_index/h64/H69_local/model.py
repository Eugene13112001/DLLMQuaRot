import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
import numpy as np, csv,json,sys,hashlib,time,gzip
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
O=Path(__file__).resolve().parent
a=np.genfromtxt(O/'events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];train=a['split']=='train';gate=a['group']=='gate';L=a['label'];M=a['mode']
assert len(a)==13830 and sum(gate)==9740
v=np.load(O/'candidates.npy',mmap_mode='r')
X=(v.astype('<u4')<<16).view('<f4')
X/=np.sqrt((X*X).mean(-1,keepdims=True)+1e-8)
layers=[8,17,26,35]
H={}
for i,l in enumerate(layers):
 H['win'+str(l)]=X[:,i,0]
 H['dif'+str(l)]=X[:,i,0]-X[:,i,1]
 if i:H['dyn'+str(l)]=H['dif'+str(l)]-H['dif'+str(layers[i-1])]
aux=np.column_stack([a[k] for k in a.dtype.names[a.dtype.names.index('gap'):]]).astype(float)
aux[:,6]=np.minimum(aux[:,6],.10)
ids=sorted(set(u[train]),key=lambda k:hashlib.sha256(('H69'+k).encode()).hexdigest())
fold=np.array([ids.index(k)%5 if k in ids else 5 for k in u])
(O/'folds.json').write_text(json.dumps({str(k):int(fold[u==k][0]) for k in sorted(set(u))}))
outcomes={'any':(L!='stable',np.ones(len(a),bool)),'pure':(L=='pure',L!='mixed'),'mixed':(L=='mixed',L!='pure'),'type':(L=='mixed',L!='stable'),'pure_all':(L=='pure',np.ones(len(a),bool)),'mixed_all':(L=='mixed',np.ones(len(a),bool))}
def weights(ii):
 _,ix,c=np.unique(u[ii],return_inverse=True,return_counts=True)
 w=1/c[ix];return w/w.mean()
def pca(z,g):
 # randomized SVD, one power iteration
 B=z@g.standard_normal((z.shape[1],20),dtype='f')
 Q=np.linalg.qr(B)[0];Q=np.linalg.qr(z@(z.T@Q))[0]
 r=Q.T@z
 _,s,V=np.linalg.svd(r,full_matrices=False)
 return V[:8],s[:8]**2/(z*z).sum()
def fit(A,B,y):
 mu=A.mean(0);sd=A.std(0).clip(1e-6)
 A=np.c_[np.ones(len(A)),np.clip((A-mu)/sd,-6,6)]
 B=np.c_[np.ones(len(B)),np.clip((B-mu)/sd,-6,6)]
 def fn(b):
  z=A@b
  return ((np.logaddexp(0,z)-y*z)@wt+15*b[1:]@b[1:],A.T@((expit(z)-y)*wt)+np.r_[0,30*b[1:]])
 opt=minimize(fn,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':300})
 assert opt.success,opt.message
 return expit(B@opt.x),np.r_[mu,sd,opt.x]
def save(file,rows):
 with (O/(file+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
start=time.monotonic();models={};chan=[];var=[];rng=np.random.default_rng(69001)
with gzip.open(O/'pred.csv.gz','wt',newline='') as out:
 writer=csv.writer(out)
 for src in ['Q','K']:
  for k in range(6):
   tr=gate&train&(M==src)&(fold!=k)
   te=fold==k
   assert not set(u[tr])&set(u[te])
   ii=np.flatnonzero(tr);jj=np.flatnonzero(te)
   PC=[];Z={};parts={};pbag={}
   for name,x in H.items():
    raw=x[ii];mu=raw.mean(0);z=raw-mu;sd=z.std(0).clip(1e-6)
    b,r=pca(z,rng)
    var.append(dict(src=src,fold=k,view=name,pc1=r[0],pc8=r.sum()))
    PC.append(((z@b.T),((x[jj]-mu)@b.T)))
    Z[name]=z/sd
    pbag[name+'_V']=b;pbag[name+'_mu']=mu
   np.savez(O/f'pca_{src}_{k}.npz',**pbag)
   for label,(positive,eligible) in outcomes.items():
    take=eligible[ii];tst=eligible[jj]
    wt=weights(ii[take]);y=positive[ii[take]].astype(float)
    assert 0<sum(y)<len(y)
    contrast=np.zeros(len(ii),dtype='f');contrast[take]=wt*(y-np.average(y,weights=wt))
    contrast/=np.sum(contrast[contrast>0])
    top=[];basis=[]
    for name,z in Z.items():
     effect=z.T@contrast;sel=np.argsort(-abs(effect))[:8]
     basis.extend((name,int(i)) for i in sel)
     top.append((z[:,sel],H[name][jj[:,None],sel]))
     for rank,c in enumerate(sel):chan.append(dict(src=src,fold=k,label=label,view=name,rank=rank+1,channel=c,effect=effect[c]))
     top[-1]=(H[name][ii[:,None],sel],top[-1][1])
     if k==5:models[src+'_'+label+'_'+name+'_effect']=effect
    sets={'native':[(aux[ii],aux[jj])],'PCA':PC,'channels':top,'nativePC':[(aux[ii],aux[jj])]+PC,'nativeCh':[(aux[ii],aux[jj])]+top,'nativeDyn':[(aux[ii],aux[jj])]+[p for n,p in zip(H,top) if n.startswith('dyn')]}
    estimates=[]
    for key,pairs in sets.items():
     A,B=[np.column_stack(t).astype(float) for t in zip(*pairs)]
     scores,pars=fit(A[take],B[tst],y)
     models[f'{src}_{k}_{label}_{key}']=pars;estimates.append(scores)
    if src=='Q' and k==0 and label=='any':writer.writerow(['source','fold','outcome','event','y',*sets])
    writer.writerows((src,k,label,i,int(positive[i]),*r) for i,r in zip(jj[tst],zip(*estimates)))
   out.flush();print(src,k,'train',len(ii),'test',len(jj),'sec',round(time.monotonic()-start,1),flush=True)
save('channels',chan);save('variance',var)
np.savez_compressed(O/'models.npz',**models)

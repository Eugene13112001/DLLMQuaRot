from pathlib import Path
src=Path('train.py').read_text()
assert "t.set_num_threads(4)" in src
head=src.split('def run():')[0].replace("'candidates.npy'","'../H70_local/candidates.npy'").replace('threads(4)','threads(2)')
body=src[src.index('    _,ids,cnt'):src.index('     net.eval()')]
body=body.replace('7000+100*k+10*j+i','seed*10+i').replace("h.writerow([s,k,c,len(tr),sum(p.numel() for p in net.parameters()),ep+1,loss/len(tr)])","losses.append(loss/len(tr))").replace('net=create(c);','losses=[];net=create(c);').replace('B=v[te]','B=v[te]')
cfg="""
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
"""
end="""
     net.eval()
     with t.no_grad():
      pr=net(B).sigmoid();pt=net(A).sigmoid()
     assert t.isfinite(pr).all() and t.isfinite(pt).all()
     pack['models'][c]=dict(state=net.state_dict(),mu=mu,sd=sd,losses=losses,train=pt,test=pr)
     del A,B
    t.save(pack,dst.with_suffix('.tmp'));dst.with_suffix('.tmp').replace(dst)
    print(count,name,len(tr),len(te),round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
"""
Path('learn.py').write_text(head+cfg+body+end)

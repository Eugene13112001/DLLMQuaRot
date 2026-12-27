from train import *
files=list(Path('weights').glob('*.pt'))
assert len(files)==108
ref=np.zeros((3,6,len(a)),dtype=float)
risk=np.zeros((3,len(a)))
for path in sorted(files):
 s,k,c=path.stem.split('_');k=int(k);net=create(c)
 data=t.load(path,map_location='cpu',weights_only=True)
 net.load_state_dict(data['state']);net.eval()
 assert all(t.isfinite(p).all() for p in net.parameters())
 te=np.flatnonzero(f==k)
 assert not set(u[te])&set(data['train_ids'])
 with t.no_grad():
  r=t.sigmoid(net(((inputs[c][te]-data['mu'])/data['sd']).clamp(-6,6))).numpy()
 j=['Q','K','both'].index(s)
 ref[j,'ABCDEF'.index(c),te]=r[:,0]
 if c=='F':risk[j,te]=r[:,1]
err=0;n=0
with gzip.open('predictions.csv.gz','rt') as h:
 for s,k,c,i,p,b in list(csv.reader(h))[1:]:
  j=['Q','K','both'].index(s);i=int(i)
  err=max(err,abs(float(p)-ref[j,'ABCDEF'.index(c),i]))
  if b:err=max(err,abs(float(b)-risk[j,i]))
  n+=1
assert n==18*len(a) and err<1e-5
print('108 checkpoints loaded, predictions reproduced',n,'max error',err)
for row in csv.DictReader(open('metrics.csv')):
 assert int(row['net'])==int(row['pure_fixed'])+int(row['mixed_fixed'])-int(row['lost'])==int(row['correct'])-int(row['base'])
print('All balances OK')

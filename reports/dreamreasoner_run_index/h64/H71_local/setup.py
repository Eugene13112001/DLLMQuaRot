from pathlib import Path
import hashlib,shutil
H=Path('../H70_local')
for line in (H/'SHA256.txt').read_text().splitlines():
 sha,k=line.split('  ',1)
 assert hashlib.sha256((H/k).read_bytes()).hexdigest()==sha,k
print('Verified',len((H/'SHA256.txt').read_text().splitlines()),'H70 artifacts')
for k in ['events.csv','folds.json','predictions.csv.gz','SHA256.txt','train.py']:
 shutil.copyfile(H/k,'h70_'+k if k in ['train.py','SHA256.txt'] else k)
s=(H/'train.py').read_text().replace("np.load('candidates.npy'","np.load('../H70_local/candidates.npy'").replace("gzip.open('predictions.csv.gz'","gzip.open('domain.csv.gz'").replace("for k in range(6):","for k in range(2):").replace("g&(f!=5)&(f!=k)","g&(f!=5)&((a['ds']=='code')==(k==0))").replace("te=np.flatnonzero(f==k)","te=np.flatnonzero((a['ds']=='code')!=(k==0))").replace("7000+100*k","7100+100*k")
assert 'te=np.flatnonzero(f==k)' not in s
Path('domain.py').write_text(s)

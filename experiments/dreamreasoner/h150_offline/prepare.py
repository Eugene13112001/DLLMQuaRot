"""Read the same token format as H144 unpack(), verify all published hashes."""
import os,hashlib,zipfile,orjson as js,gzip,numpy as np,pandas as pd,shutil,json
from pathlib import Path
os.chdir(Path(__file__).parent)
def sha(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
files={}
for h,names in [(147,['blocks.csv.gz']),(149,['traces.csv','gates.csv.gz','regression.py'])]:
 for name in names:
    d=Path('../h%d_offline'%h);f=d/name
    digest=sha(f)
    assert digest+'  '+name in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()
    files[name]=digest
    shutil.copyfile(f,name)
src=Path.home()/'Downloads/h115_full.zip'
tok=Path('../h100_offline/tokenizer.json')
files['tokenizer.json']=sha(tok)
assert files['tokenizer.json']=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
assert sha(src)=='19d1dcd06a6bb414ff38f4c0b2d8ba9a824b097e1d34521cea77015874bf69d1'
files['h115_full.zip']=sha(src)
z=zipfile.ZipFile(src)
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
by={k:j for k,j in g.groupby('tag')}
allids=[];offset=[0]
for ix,r in enumerate(a.itertuples()):
 raw=z.read(('training/raw/' if r.training else 'source/')+r.tag+'.jsonl.gz')
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 ids=[-1]*int(r.length+64)
 count=0
 for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
    x=js.loads(line)
    if type(x)==list:b,s,q,_,c,h,t,p=x[:8];w=None
    else:
        b=x['block'];c=x['chosen'];h=x['hidden'];t=x['tokens'];w=x.get('written',x.get('committed_tokens'))
    if w is None:w=[t[h.index(i)] for i in c]
    assert len(c)==len(w)
    for i,v in zip(c,w):
        k=b+i
        assert k>=0 and ids[k]==-1
        ids[k]=v
    count+=len(c)
 assert n==r.steps and count>=r.length and min(ids[:count])>=0
 if r.tag in by:
    u=by[r.tag]
    assert np.array_equal(np.take(ids,u.block+u.qpos),u.token)
 allids.extend(ids[:r.length]);offset.append(len(allids))
 if ix%200==0:print(ix,len(allids),flush=True)
np.savez_compressed('tokens.npz',ids=np.asarray(allids,np.int32),offset=np.asarray(offset,np.int64),tags=a.tag.to_numpy(dtype=str))
files['tokens.npz']=sha(Path('tokens.npz'))
Path('inputs.json').write_bytes((json.dumps(files,indent=2)+'\n').encode())
print('OK',len(a),len(g),len(allids))

from core import *
from prepare import src,refs
cat=pd.read_csv('../h160_offline/catalog.csv')
iv=pd.read_csv(src(155,'inventory.csv'));keys=iv[iv.primary].set_index(['archive','key']).sha
seq=load('../h160_offline/sequences.jsonl.gz')
need=set(u.query('A_loop==0 and B_loop==0')[['A_sha','B_sha']].values.ravel())
meta=cat.set_index('sha')
out={}
with gzip.open('schedule.jsonl.gz','wb',compresslevel=3) as dest:
 for scope in ['native','edits']:
  for k,uid,mode,source,blocks,_ in map(js.loads,gzip.open(src(155,scope+'.jsonl.gz'))):
   if (scope,k) not in keys.index:continue
   h=keys.at[(scope,k)]
   if h not in need:continue
   s=seq[h];steps=[]
   for b,x,ts in blocks:
    for j,val in enumerate(x):
     if 0<=b+j<len(s):
      assert len(steps)==b+j and val==s[b+j]
      steps.append(ts[j])
   assert len(s)==len(steps) and min(steps)>0
   dest.write(js.dumps([h,steps])+b'\n')
   out[h]=np.array(steps,dtype=np.int32)
assert set(out)==need
print('timelines',len(out),flush=True)
Path('schedule_sources.json').write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))

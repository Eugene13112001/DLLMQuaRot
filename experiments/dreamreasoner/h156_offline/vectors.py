from common import *
from concurrent.futures import ThreadPoolExecutor
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
H=P/'dream_h64_pilot100_4x32_24576_v1'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
o=get('coverage.csv');h=get(src(154,'inventory.csv'))
x=h[h.uid.isin(o.uid)]
e=get('earlier_hits.csv');a=get('exact_hits.csv')
with zipfile.ZipFile(Z) as z:
 assert {k.split('/')[-2] for k in z.namelist() if k.startswith(U) and k.endswith('/hidden.bf16')}==set(h[h.src=='H82'].key)
assert {f.parent.name for f in H.glob('*/hidden.bf16') if f.parent.name in h.key.values}==set(h[h.src=='H64'].key)
def check(r):
 if r.src=='H82':
  with zipfile.ZipFile(Z) as z:
   buf=z.read(U+r.key+'/hidden.bf16')
   tr=z.read(U+r.key+'/trace.jsonl.gz')
   meta=js.loads(z.read(U+r.key+'/meta.json'))
 else:
  buf=(H/r.key/'hidden.bf16').read_bytes();tr=(H/r.key/'trace.jsonl.gz').read_bytes()
  meta=next(f for f in js.loads((H/'index.json').read_bytes()) if f['job']['key']==r.key)
 assert sha(buf)==r.hidden_sha and sha(tr)==r.sha and len(buf)==r.bytes and meta['layers']==[8,17,26,35]
 arrays={};pos=0;total=0
 near=e[e.key==r.key]
 for n,raw in enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1):
  cap=raw.get('capture');index=raw.get('h64_index')
  if not cap and index is None:continue
  ix=cap['positions'] if cap else list(range(32))
  off=cap['offset'] if cap else index*1048576
  assert pos==off
  total+=1;pos+=len(ix)*32768
  for t in near[near.n==n].itertuples():
   row=o.loc[t.row]
   assert row['canonical']==r.key and n<row.n
   m=np.frombuffer(buf,dtype='<u2',offset=off,count=4*len(ix)*4096).reshape(4,len(ix),4096)
   for side in ['L','R']:
    assert (row[side] in ix)==getattr(t,side)
    if row[side] in ix:
     v=m[:,ix.index(row[side])].copy()
     assert np.isfinite((v.astype('uint32')<<16).view('f')).all()
     arrays[f'r{t.row}_{side}']=v
 assert pos==len(buf) and total==r.captures
 return dict(key=r.key,uid=r.uid,mode=r.mode,source=r.src,steps=n,captures=total,bytes=pos,sha256=r.hidden_sha),arrays
arrays={};stats=[]
with ThreadPoolExecutor(2) as pool:
 for stat,ar in pool.map(check,x.itertuples()):stats.append(stat);arrays.update(ar)
np.savez_compressed('earlier_only.npz',**arrays)
save(stats,'checked_files.csv')
missing=[]
for r in o[o.capture & ~o.has_file].itertuples():
 with zipfile.ZipFile('../h106_offline/h82_extra.zip') as z:
  m=js.loads(z.read(r.key+'/meta.json'));tr=z.read(r.key+'/trace.jsonl.gz')
  assert sha(tr)==r.sha and r.key+'/hidden.bf16' not in z.namelist()
  cap=js.loads(gzip.decompress(tr).splitlines()[r.n-1])['capture']
  missing.append(dict(row=r.row,key=r.key,sha=m['sha256']['hidden.bf16'],layers=m['layers'],filename=U+r.key+'/hidden.bf16',capture=cap,L=r.L,R=r.R))
Path('remote_slice.json').write_bytes(js.dumps(missing,option=js.OPT_INDENT_2))
print('checked',len(stats),sum(s['captures'] for s in stats),sum(s['bytes'] for s in stats),len(arrays),'earlier vectors')

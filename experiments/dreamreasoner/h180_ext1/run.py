"""H180-A/B. One exclusive owner of a restartable result directory."""
import csv,sys,gzip,json,time,zipfile,hashlib,io,os
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import worker as w
dest=root/'results'
digest=(root/'package.sha256').read_text().strip()
assert __debug__
for name,val in json.loads((root/'manifest.json').read_bytes()).items():
    assert w.sha(root/name)==val,name
jobs=w.jobs(root)
spec=json.loads((root/'input/protocol.json').read_bytes())
grid=list(csv.reader((root/'input/AB_grid.csv').read_text().splitlines()))[1:]
assert len(grid)==len(set(map(tuple,grid)))==19 and grid[0]==['BF','ZZ','ZZ']
assert len(jobs)==1674 and len(set(a['input_sha'] for a in jobs.values()))==1674
assert [a['pilot'] for a in jobs.values()]==[True]*40+[False]*1634
def compact(x):return json.dumps(x,allow_nan=False,separators=(',',':')).encode()
for a in jobs.values():
    assert hashlib.sha256(compact([a['prompt_ids'],a['prefix_ids'],a['block_ids']])).hexdigest()==a['input_sha']
    assert len(a['prompt_ids'])==a['true_prompt_length'] and a['mask_id']==spec['mask_id']
    assert len(a['hidden'])>=2 and len(a['hidden'])==len(a['bf_tokens'])==len(a['bf_probs'])
    assert a['qpos']==a['hidden'][a['probs'].index(max(a['probs']))]
    assert len(a['block_ids'])==32 and len(a['prefix_ids'])>=32
print('H180 A/B inputs verified',len(jobs),Counter(a['mode'] for a in jobs.values()),'evaluations',19*len(jobs))
if sys.argv[2]=='check':sys.exit(0)
w.disk(root)
dest.mkdir(exist_ok=True)
data={}
def progress():
    ok=sum(r['status']=='PASS' for r in data.values())
    msg=f'H180-AB {len(data)}/1674 | {len(data)*19}/31806 evaluations | PASS {ok} REVIEW {len(data)-ok} | remaining {1674-len(data)}'
    w.atomic(root/'summary.txt',msg+'\n')
    print(time.strftime('%FT%TZ',time.gmtime()),msg,flush=True)
def file(k):return dest/(k+'.json.gz')
def read(k):
    meta=json.loads((dest/(k+'.done')).read_bytes())
    assert meta['sha256']==w.sha(file(k)) and meta['package']==digest and meta['input_sha']==jobs[k]['input_sha']
    assert meta['job']==k and meta['status'] in {'PASS','REVIEW'}
    return meta
for k in jobs:
    if (dest/(k+'.done')).exists():data[k]=read(k)
progress()
if sys.argv[2]=='prepare':
    w.load(root,False)
    print('H180 CPU environment and source validation OK')
    sys.exit(0)
if sys.argv[2]=='run':
    import torch,measure
    with torch.inference_mode():
        rt=w.load(root,True)
        w.atomic(root/f'environment_{time.time_ns()}.json',w.encode(rt.env))
        for idx,(k,a) in enumerate(jobs.items()):
            if idx==40:
                if not (root/'PILOT').exists():
                    pilot=[data[j] for j,r in jobs.items() if r['pilot']]
                    counts=Counter(r['mode'] for r in pilot if r['status']=='PASS')
                    print('Engineering pilot exact replay by source',counts)
                    if min(counts['K'],counts['Q'])==0:
                        sys.exit('Pilot replay failed for an entire mode; inspect REVIEW before continuing')
                    w.atomic(root/'PILOT',w.encode(counts))
            if k in data:continue
            w.disk(root)
            started=time.monotonic()
            print('START',k,a['uid'],a['mode'],a['position_start'],flush=True)
            out=measure.run(rt,a,root,grid,spec['thresholds'])
            meta=dict(job=k,uid=a['uid'],mode=a['mode'],pilot=a['pilot'],fold=a['fold'],depth=a['depth'],
                package=digest,input_sha=a['input_sha'],gpu=rt.env['gpu'],status=out['status'],
                violations=sum(m['measured_violation'] for m in out['rows'].values()),seconds=round(time.monotonic()-started,3))
            payload=gzip.compress(compact(dict(meta=meta,**out)),compresslevel=2,mtime=0)
            w.disk(root,len(payload))
            w.atomic(file(k),payload)
            meta['sha256']=hashlib.sha256(payload).hexdigest()
            w.atomic(dest/(k+'.done'),w.encode(meta))
            data[k]=read(k)
            progress()
    w.atomic(root/'COLLECTED',str(len(data))+'\n')
elif sys.argv[2]=='finish':
    assert len(data)==len(jobs) and (root/'COLLECTED').exists()
    buf=io.StringIO()
    table=csv.DictWriter(buf,list(next(iter(data.values()))))
    table.writeheader()
    table.writerows(data.values())
    w.atomic(root/'per_id.csv',buf.getvalue())
    archive=root/'h180_ab.zip'
    tmp=root/'h180_ab.zip.part'
    with zipfile.ZipFile(tmp,'w',allowZip64=True) as z:
        for folder in (root,root/'input',dest):
            for f in sorted(folder.iterdir()):
                if f.is_file() and (f.name in ('PILOT','COLLECTED') or f.suffix in ('.sha256','.py','.sh','.json','.gz','.txt','.csv','.done','.log')) and f.name!='h180_ab.zip.sha256':
                    w.disk(root,f.stat().st_size)
                    z.write(f,f.relative_to(root).as_posix())
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(archive)
    checksum=w.sha(archive)
    w.atomic(root/'h180_ab.zip.sha256',checksum+'  h180_ab.zip\n')
    w.atomic(root/'FINISHED',checksum+'\n')
    print('Archive verified',archive,checksum)
else:raise ValueError(sys.argv[2])

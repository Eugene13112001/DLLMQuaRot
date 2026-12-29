from pathlib import Path
import tempfile,sys,os,gzip,csv,shutil,json
os.chdir(Path(__file__).parent)
sys.path.insert(0,str(Path.cwd()))
import types
w=types.ModuleType('worker')
w.__file__=str(Path('worker.py').resolve())
worker=Path('launch.sh').read_text().split("<<'PY123'\n")[1].split('\nPY123\n')[0]+'\n'
exec(compile(worker,w.__file__,'exec'),w.__dict__)
source=Path.home()/'Downloads/h94.zip'
w.guard=lambda:None
w.shutil.disk_usage=lambda p:type('S',(),{'free':100*2**30})
with tempfile.TemporaryDirectory() as d:
 w.O=Path(d);w.R=w.O/'results';w.R.mkdir()
 (w.O/'worker.py').write_bytes(worker.encode())
 (w.O/'queue.sh').write_bytes(b'test')
 w.execute('prepare',source)
 plan={r['fid']:r for r in csv.DictReader(open('../h123_offline/results/H94_repair.csv'))}
 assert len(list(w.R.iterdir()))==129
 for j in w.pr['plan']:
  fid=j['fid'];p=plan[fid]
  for a in 'AE':assert (w.getmeta(j,a)==None)==bool(int(p['A_needed' if a=='A' else 'E_conditional']))
 print('PLAN OK')
 # Synthetic replay on CPU: B prefix followed by archived A steps, optional forced E.
 import zipfile
 z=zipfile.ZipFile(source)
 w.tok=type('T',(),{'decode':lambda self,*a,**kw:'test'})()
 for j in w.pr['plan']:
  fid=j['fid']
  if w.getmeta(j,'A'):continue
  old=json.loads(z.read(w.getfile(j,'A','meta.json')))
  pre=w.reference_history[fid][:-1]
  path=pre+list(w.rows(z.read(w.getfile(j,'A','trace.jsonl.gz'))))[old['fork']-1:]
  r=w.start(j,'A');d=w.temp()
  with gzip.open(d/'trace.jsonl.gz','wb') as g:
   for b,s,q,c,h,t,pred,v in path:
    a=w.commit(r,b,s,q,h,t,pred)
    assert a['chosen']==c and a['written']==v
    g.write(w.enc(a)+b'\n')
  res=json.loads(z.read(w.getfile(j,'A','result.json')))
  assert all(r['tokens_by_pos'][i]==v for i,v in enumerate(res['token_ids']))
  w.finish(d,j,'A',r,res,'generated',w.time.monotonic())
  if not w.getmeta(j,'E'):
   # Test actual forcing on a synthetic divergent delayed prediction
   paths=[list(x) for x in path[:j['n']+r['lock']['delay']]]
   last=paths[-1];last[5]=last[5].copy();last[5][last[4].index(j['B'])]+=1
   # Only replay choosing E after a matching patched A in a separate mock.
   orig=w.getmeta;w.getmeta=lambda *args:None
   try:
    e=w.start(j,'E')
    for b,s,q,c,h,t,pred,v in paths:a=w.commit(e,b,s,q,h,t,pred)
    assert a['forced'] and e['lock']['written']==j['tb']
   finally:w.getmeta=orig
 print('16 synthetic A and 3 synthetic E force tests OK')
 w.execute('prepare',source)
 assert len(list(w.R.iterdir()))==148
 assert w.digest(w.O/'h123a.zip')==(w.O/'FINISHED').read_text()[:64]
 print('archive, resume and aliases OK')

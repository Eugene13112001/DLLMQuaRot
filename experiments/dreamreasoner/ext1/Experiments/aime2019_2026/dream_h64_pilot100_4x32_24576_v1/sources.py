import io,requests,os,sys,hashlib,time,json,re
from pathlib import Path
import pyarrow.parquet as pq
D=Path(sys.argv[1])
D.mkdir(exist_ok=True,parents=True)
def fetch(url,span=None):
 for t in range(4):
  try:
   with requests.get(url,headers={'Range':'bytes='+span} if span else {},timeout=50,stream=True) as r:
    r.raise_for_status()
    if span:
     assert r.status_code==206 and r.headers['Content-Range'].startswith('bytes '+span+'/'),(r.status_code,r.headers.get('Content-Range'))
    return r.content
  except Exception:
   if t==3:raise
   time.sleep(2**t)
def save(p,b):
 tmp=p.with_suffix('.tmp');tmp.write_bytes(b);tmp.replace(p)
def gather(ds,rev,kind):
 url='https://huggingface.co/'
 index=D/(kind+'_index.json')
 if not index.exists():save(index,fetch(url+'api/datasets/'+ds+'/tree/'+rev+('/data' if kind=='code' else '')+'?recursive=true'))
 rows=0
 for a in json.loads(index.read_bytes()):
  path=a['path']
  if '/train-' not in path or not path.endswith('.parquet'):continue
  addr=url+'datasets/'+ds+'/resolve/'+rev+'/'+path
  dest=D/(kind+'_'+path.replace('/','_')+'.json')
  if not dest.exists():
   if kind=='math':
    data=fetch(addr)
    assert len(data)==a['size']
    tab=pq.ParquetFile(io.BytesIO(data)).read(columns=['problem','level'])
   else:
    size=a['size']
    class Remote(io.RawIOBase):
     pos=0
     def readable(self):return True
     def seekable(self):return True
     def tell(self):return self.pos
     def seek(self,offset,whence=0):
      self.pos=[0,self.pos,size][whence]+offset
      return self.pos
     def read(self,n=-1):
      j=min(size,self.pos+n) if n>=0 else size
      if j<=self.pos:return b''
      assert j-self.pos<16*1024**2
      b=fetch(addr,str(self.pos)+'-'+str(j-1))
      assert len(b)==j-self.pos
      self.pos=j
      return b
    tab=pq.ParquetFile(Remote()).read(columns=['name','description','cf_rating','difficulty'],use_threads=False)
   save(dest,json.dumps(tab.to_pylist(),ensure_ascii=False).encode())
  v=json.loads(dest.read_bytes())
  rows+=sum(1 for x in v if kind=='math' or (x['cf_rating'] or 0)>=1500)
  print(dest,rows,flush=True)
  if kind=='code' and rows>=750:break
 assert rows>=500
gather('EleutherAI/hendrycks_math','21a5633873b6a120296cce3e2df9d5550074f4a3','math')
gather('deepmind/code_contests','802411c3010cb00d1b05bad57ca77365a3c699d6','code')

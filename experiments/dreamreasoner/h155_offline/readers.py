from common import *
base=D.parent/'h111_offline';sys.path.insert(0,str(base))
from reader import jobs,R
iv=get(src(111,'coverage.csv')).set_index('key')
iv=iv.loc[get(src(141,'edits_inventory.csv')).key]
def rawjobs():
 seen=set()
 for name in ['H82','H35','Legacy']:
  for source,ds,i,k,raw,_,_ in jobs(name):
   if k in iv.index and k not in seen and sha(raw)==iv.at[k,'trace_sha']:
    seen.add(k);yield k,raw
 z=zipfile.ZipFile('../h106_offline/h82_extra.zip')
 for f in z.namelist():
  if f.endswith('/trace.jsonl.gz'):yield f.split('/')[0],z.read(f)
 for typ,path,prefix in [('H94',P/'h94.zip','results/'),('H104','../h106_offline/h104_snapshot.zip','')]:
  z=zipfile.ZipFile(path)
  for k in iv[iv.src==typ].index:yield k,z.read(prefix+k+'/trace.jsonl.gz')
 for r in iv[iv.src=='H17'].itertuples():
  with zipfile.ZipFile(R/r.archive) as z:yield r.Index,z.read(r.member)
def parse(x):
 if type(x)==list:return x[0],x[1],x[4],x[5],x[6],x[7],None
 return x['block'],x['step'],x['chosen'],x['hidden'],x['tokens'],x['probs'],x.get('written',x.get('committed_tokens'))

def raw_parts(part,keys):
 if part=='native':
  z=zipfile.ZipFile(P/'h115_full.zip')
  for r in get(src(150,'traces.csv')).itertuples():
   if r.tag in keys:yield r.tag,z.read(('training/raw/' if r.training else 'source/')+r.tag+'.jsonl.gz')
 else:
  for k,raw in rawjobs():
   if k in keys:yield k,raw

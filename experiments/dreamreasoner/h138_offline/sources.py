from pathlib import Path
import zipfile,hashlib,sys
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
def sha(x):return hashlib.sha256(x).hexdigest()
sys.path.insert(0,str(D.parent/'h104_offline'))
from reader import jobs
def alljobs(iv,z):
    seen=set()
    with zipfile.ZipFile(P/'h115_full.zip') as f:
        for key in iv[iv.src=='H115'].index:yield key,f.read('source/'+key[4:]+'.jsonl.gz')
    for s in ['H82','H35','H64','Legacy']:
        for _,_,_,k,raw,_,_ in jobs(s):
            if k in iv.index and k not in seen and sha(raw)==iv.at[k,'sha']:
                seen.add(k);yield k,raw
    for name in ['h82','h84']:
        with zipfile.ZipFile(D.parent/'h106_offline'/f'{name}_extra.zip') as f:
            for k in f.namelist():
                if k.endswith('/trace.jsonl.gz'):yield ('84@' if name=='h84' else '')+k.split('/')[0],f.read(k)
    for s,path,pref in [('H94',P/'h94.zip','results/'),('H104',D.parent/'h106_offline/h104_snapshot.zip','')]:
        with zipfile.ZipFile(path) as f:
            for k in iv[iv.src==s].index:yield k,f.read(pref+k+'/trace.jsonl.gz')
    for k in iv[iv.src=='H123A'].index:yield k,z.read('results/'+k[5:]+'/trace.jsonl.gz')

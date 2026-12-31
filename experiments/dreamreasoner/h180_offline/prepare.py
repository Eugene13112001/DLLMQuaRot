"""Frozen H179 request catalogue, plus separate diagnostic replays."""
import pandas as pd,numpy as np,sys,json,hashlib,gzip,zipfile,orjson as js
from pathlib import Path
R=Path('out'); O=R/'h180_offline'
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
files={}
def check(f):
    f=R/f
    h=sha(f)
    assert h+'  '+f.name in (f.parent/'SHA256.txt').read_text('utf8').splitlines(),f
    files[f.as_posix()]=h
    return f
iv=pd.read_csv(check('h144_offline/inventory.csv')).set_index('key')
a=pd.read_csv(check('h179_offline/panel.csv.gz'),low_memory=False,usecols='index src uid mode primary strict Y state fingerprint gate'.split())
sources=['H35','H115','H82','H104','H64','H84']
s=pd.concat([pd.read_csv(check('h172_offline/'+k+'.csv.gz'),usecols=['key','n','fingerprint','state','src']) for k in sources],ignore_index=True)
assert s[['fingerprint','state','src']].equals(a.iloc[:len(s)][['fingerprint','state','src']])
s=s.join(a[['index','uid','mode','primary','strict','gate','Y']])
assert (s['mode']==s.key.map(iv['mode'])).all() and (s.uid==s.key.map(iv.uid)).all()
s.to_csv(O/'source_links.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
print(len(s),s.primary.sum())
jobs=js.loads(gzip.open(R/'h168_diagnostics/jobs.json.gz').read())
pos=pd.read_csv(check('h173_offline/h144_positions.csv.gz'),float_precision='round_trip')
tapes=[js.loads(l) for l in gzip.open(check('h144_offline/replay64.jsonl.gz'))]
z=zipfile.ZipFile(R/'h168_diagnostics/H168_diagnostics88.zip')
for name in ['jobs.json.gz','H168_diagnostics88.zip']:
    f=R/'h168_diagnostics'/name;files[f.as_posix()]=sha(f)
assert sha(R/'h168_diagnostics/H168_diagnostics88.zip')=='ce4a74e05ee948c85874a4439e6e87ec2e4a2a2700281b75bcb87181dee73ef2'
diag=[]
def add(src,k,n,uid,m,b,h,t,p,bt,bp,state,link):
    if len(h)<2:return
    i,j=np.argmax(p),np.argmax(bp)
    gap=max(p)-sorted(p)[-2];bgap=max(bp)-sorted(bp)[-2]
    ok=min(gap,bgap)>0 and max(p+bp)<=.9
    diag.append(dict(src=src,key=k,n=n,uid=uid,mode=m,block=b,state=state,q=h[i],b=h[j],
        tq=t[i],tb=t[j],qb=bt[i],bb=bt[j],masks=len(h),Y=2*int(t[j]!=bt[j])+int(i!=j),
        eligible=ok,original=link))
for (state,m),g in pos.groupby(['input_sha','mode']):
    choices=[r for r in tapes if r['input_sha']==state]
    r=next((x for x in choices if x['mode']==m),choices[0])
    h=g.position.tolist();p=g.qp.tolist();t=g.qt.tolist()
    link=r['mode']==m and h==r['hidden'] and t==r['q_tokens'] and p==r['q_probs']
    add('H144',r['key'],r['n'],r['uid'],m,r['position_start']-len(r['prompt_ids']),h,t,p,g.bt.tolist(),g.bp.tolist(),state,link)
for r in jobs:
    x=js.loads(z.read(r['id']+'.json'));h,t,p=x['reference'][:3]
    add('H168',r['key'],r['step'],r['uid'],r['mode'],r['position_start']-r['true_prompt_length'],h,t,p,
        x['bf']['tokens'],x['bf']['confidence'],r['id'],t==x['quant']['tokens'] and p==x['quant']['confidence'])
d=pd.DataFrame(diag)
print(d.groupby(['src','eligible','original']).size())
assert len(d)==204 and d.eligible.sum()==132
d.to_csv(O/'diagnostics.csv',index=False)
(O/'inputs.json').write_text(json.dumps(files,indent=2))

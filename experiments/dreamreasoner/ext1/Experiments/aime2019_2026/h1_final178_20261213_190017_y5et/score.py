import sys,json,gzip,hashlib,csv,base64,zipfile
import numpy as np
from pathlib import Path
src,out=map(Path,sys.argv[1:3])
def sha(b):return hashlib.sha256(b).hexdigest()
labels=json.loads(gzip.decompress(base64.b64decode((out/'labels.b64').read_bytes())))
def write(name,rows):
 if not rows:return
 with (out/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def calc(x,mode,subset):
 y=np.array([r['err'] for r in x])
 if not y.sum():print(mode,subset,'no errors',len(y));return
 ids,inv=np.unique([r['id'] for r in x],return_inverse=True)
 inv=inv.ravel();n=len(ids)
 w=np.random.default_rng(20261212).multinomial(n,[1/n]*n,10000)
 w=np.vstack([np.ones(n),1-np.eye(n),w])
 def ap(col):
  v=np.array([r[col] for r in x])
  bins=np.unique(v[y==1])[::-1]
  den=w@np.stack([np.bincount(inv[v>=k],minlength=n) for k in bins]).T
  hit=w@np.stack([np.bincount(inv[(v==k)&(y==1)],minlength=n) for k in bins]).T
  return (hit*hit.cumsum(1)/den.clip(1)).sum(1)/np.where(hit.sum(1)>0,hit.sum(1),np.nan)
 scores={k:ap(k) for k in ('static','dynamic','previous','max_abs','q_jump','low_conf','switch')}
 diff=scores['dynamic']-scores['static']
 boot=diff[n+1:];lo,hi=np.nanpercentile(boot,[2.5,97.5])
 a=dict(mode=mode,subset=subset,digits=len(y),errors=int(y.sum()),ids=n,error_ids=len(set(inv[y==1])),base=float(y.mean()),**{k:v[0] for k,v in scores.items()},delta=diff[0],lo=lo,hi=hi,valid_boot=int(np.isfinite(boot).sum()))
 results.append(a)
 for i,d in zip(ids,diff[1:n+1]):loo.append(dict(mode=mode,subset=subset,removed=i,delta=d))
 print(f"{mode} {subset} | digits {len(y)} errors {y.sum()} in {a['error_ids']} IDs | base {y.mean():.5f}")
 print(f" AP static {a['static']:.5f} dynamic {a['dynamic']:.5f} delta {diff[0]:+.5f} 95% CI [{lo:+.5f}, {hi:+.5f}] valid {a['valid_boot']}/10000")
 print(f" AP prev {a['previous']:.5f} max {a['max_abs']:.5f} Q jump {a['q_jump']:.5f} low conf {a['low_conf']:.5f} switch {a['switch']:.5f}")
paths=[src/(s+'.json') for s in labels if (src/(s+'.json')).is_file()]
records=[];manifest=[];results=[];loo=[]
for path in paths:
 stem=path.stem
 ref,entries=labels[stem];d=json.loads(path.read_bytes());m=d['meta']
 f=src/(stem+'.digits.gz');data=f.read_bytes()
 assert ref==m['ref_hash'] and sha(data)==d['hashes'][1] and stem==str(m['id'])+'_'+m['mode'],stem
 lookup={}
 for l in gzip.decompress(data).splitlines():
  a=json.loads(l);pos=a[0]+a[2]
  assert pos not in lookup
  lookup[pos]=a
 for pos,block,step,digit,prev,err,expr,gold,actual,idx in entries:
  s,t,j,z,cur,old,q,b=lookup[pos]
  assert q and s==block and t==step and z[0]==15+digit and z[4]==prev and old and z[0]!=z[1],(stem,pos)
  def gap(a,k):return a[k][0]-a[k][1]
  e=gap(cur,0)-gap(cur,1);prior=gap(old,0)-gap(old,1)
  records.append(dict(id=m['id'],mode=m['mode'],pos=pos,expr=expr,actual=actual,gold=gold,idx=idx,err=err,static=abs(e),dynamic=abs(e-prior),previous=abs(prior),max_abs=max(abs(e),abs(prior)),q_jump=abs(gap(cur,0)-gap(old,0)),low_conf=-cur[0][0],switch=int(prev!=z[0]),bf_correct=int(z[2]==15+int(gold[idx])),bf_take=b,e=e,e_prev=prior,step=t,block=s))
 manifest.append(dict(path=str(path),digits=str(f),sha=sha(data),ref_hash=ref,signature=m['sig'],n=len(entries)))
assert manifest and len(set(a['signature'] for a in manifest))==1
write('sources.csv',manifest);write('predictions.csv',records)
print('Verified',len(paths),'/178 | matched digits',len(records))
if len(paths)==178:assert len(records)==3818 and sum(r['err'] for r in records)==31
errors=[r for r in records if r['err']]
print('BF16 correct on Q errors at same state',sum(r['bf_correct'] for r in errors),'/',len(errors))
for r in errors:print(r['id'],r['mode'],r['expr'],'=',r['actual'],'expected',r['gold'],'digit index',r['idx'],'BF correct',r['bf_correct'],'S %.3f D %.3f'%(r['static'],r['dynamic']))

for mode in ['all','qumix_k4v4','dllm_kvq_k4v4']:
    x=[r for r in records if mode=='all' or mode==r['mode']]

    print("\\n"+"="*65)
    print(mode)
    print("="*65)

    for subset,excluded in [
        ('ready',()),
        ('no85',(85,)),
        ('no2041',(2041,)),
        ('no2045',(2045,)),
        ('no2041_2045',(2041,2045)),
        ('no85_2041_2045',(85,2041,2045)),
    ]:
        sub=[r for r in x if r['id'] not in excluded]
        calc(sub,mode,subset)

write('ap.csv',results);write('leave_one_id_out.csv',loo)



import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,sys,json,zipfile,hashlib,io,csv,gzip
from pathlib import Path
from collections import Counter
H=Path.home()/'Downloads/dream_h64_pilot100_4x32_24576_v1'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def hid(v,h):
 out=[]
 for layer in v:
  z=(layer.astype('uint32')<<16).view('float32')
  norms=np.linalg.norm(z,axis=1)
  for ix in [np.arange(32),h]:
   b=z[ix];n=norms[ix];w=b/np.maximum(n[:,None],1e-8)
   out.extend([np.log1p(n.mean()),n.std()/max(n.mean(),1e-8),n.max()/max(n.mean(),1e-8),np.linalg.norm(w.mean(0)),abs(w).max(),np.mean(abs(w)),np.linalg.norm(b.mean(0))/max(n.mean(),1e-8)])
 return np.array(out)
def run(kind,archive=None):
 rows=[];aud=[];events=[]
 if kind=='H64':
  jobs=json.loads((H/'index.json').read_bytes());sig=sha(H/'protocol.json')
  assert sig=='c07d1aadf80f4d314b865d89a5b78a33d8405ef2ed49c9c9c596f445b9adab26'
 else:
  assert sha(archive)=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
  z=zipfile.ZipFile(archive);sums=json.loads(z.read('manifest.json'))
  def get(n):
   b=z.read(n);assert hashlib.sha256(b).hexdigest()==sums[n];return b
  jobs=json.loads(get('plan.json'));sig=hashlib.sha256(get('protocol.json')).hexdigest()
 for num,j in enumerate(jobs,1):
  if kind=='H64':
   meta=j;j=meta['job'];uid=j['uid'];d=H/j['key'];assert json.loads((d/'meta.json').read_bytes())==meta and meta['protocol']==sig
   for name in ['result.json','trace.jsonl.gz']:assert sha(d/name)==meta['sha'][name]
   stream=gzip.open(d/'trace.jsonl.gz','rb');hf=open(d/'hidden.bf16','rb');digest=hashlib.sha256()
  else:
   uid=j['ds']+str(j['id']);key=j['key'];meta=json.loads(get(key+'.json'));blob=get(key+'.jsonl.gz')
   assert meta['job']==j and meta['protocol']==sig and hashlib.sha256(blob).hexdigest()==meta['trace_sha']
   stream=gzip.GzipFile(fileobj=io.BytesIO(blob))
  mode='Q' if j['mode'].startswith('q') else 'K';last=None;ix=0;start=len(rows);ng=0
  with stream:
   for n,line in enumerate(stream,1):
    x=json.loads(line);assert x['n']==n
    h=x['hidden'];q=x['q'];p=x['probs'];b=x['block'];ch=x['chosen']
    if b!=last:
     if last is not None:assert b>last
     last=b
     r=dict(source=kind,mode=mode,uid=uid,ds=j['ds'],block=b,seq=len(rows)-start,steps=0,revealed=0,gate=0,flip=0,pure=0,mixed=0,fixed=0,lost=0,extra=0,extra_flip=0,conf=0.,gap=0.,low=0,first_flip=0,first_pure=0,first_mixed=0)
     r.update({k:0. for k in ['at_step','at_left','at_conf','at_gap','at_mean','at_sd','at_sep','at_near','at_token','at_entropy']})
     r.update({'h'+str(k):0. for k in range(56)})
     rows.append(r)
    top=max(p);gap=top-sorted(p)[-2] if len(h)>1 else 1.
    r['steps']+=1;r['revealed']+=len(ch);r['conf']+=top;r['gap']+=gap;r['low']+=int(top<=.6)
    if kind=='H64':
     if x['h64_index'] is None:
      assert not x['gate'];continue
     assert x['h64_index']==ix;ix+=1
     raw=hf.read(1048576);digest.update(raw);v=np.frombuffer(raw,'<u2').reshape(4,32,4096)
     assert not ((v&32640)==32640).any()
    elif not x['gate']:continue
    bp=x['bf_probs'];ref=set(x['bf_rank']);diff=set(q)^ref;flip=int(bool(diff));mixed=int(any(x['tokens'][h.index(pos)]!=x['bf_tokens'][h.index(pos)] for pos in diff));pure=flip-mixed
    if not x['gate']:
     r['extra']+=1;r['extra_flip']+=flip;continue
    assert len(q)==1 and len(ref)==1
    ng+=1;r['gate']+=1;r['flip']+=flip;r['pure']+=pure;r['mixed']+=mixed
    r['fixed']+=int(flip and set(ch)==ref);r['lost']+=int(not flip and set(ch)!=ref)
    events.append(dict(uid=uid,mode=mode,block=b,step=r['steps'],gate_index=r['gate'],flip=flip,pure=pure,mixed=mixed))
    if r['gate']==1:
     a=h.index(q[0]);c=max((i for i in range(len(h)) if i!=a),key=lambda i:(p[i],-h[i]))
     r.update(first_flip=flip,first_pure=pure,first_mixed=mixed,at_step=r['steps'],at_left=len(h),at_conf=top,at_gap=gap,at_mean=np.mean(p),at_sd=np.std(p),at_sep=abs(h[a]-h[c]),at_near=sum(top-t<=.02 for t in p))
     if kind=='H64':
      r['at_token']=min(x['top2_probs'][i][0]-x['top2_probs'][i][1] for i in [a,c])
      r['at_entropy']=np.mean(x['entropy'])
      r.update({'h'+str(k):w for k,w in enumerate(hid(v,h))})
  if kind=='H64':
   assert not hf.read(1) and ix==meta['checks'] and digest.hexdigest()==meta['sha']['hidden.bf16'] and n==meta['passes'];hf.close()
  else:assert n==j['passes'] and ng==j['checks']
  aud.append(dict(key=j['key'],passes=n,gate=ng,blocks=len(rows)-start,verified=1))
  if num%10==0:print(kind,num,len(rows),len(events),flush=True)
 if kind=='H35':assert len(jobs)==226 and len(events)==31138 and sum(j['passes'] for j in aud)==756531
 if kind=='H64' and len(jobs)==52:assert len(events)==9740 and sum(x['pure'] for x in rows)==3383 and sum(x['mixed'] for x in rows)==612
 dest=Path(kind);dest.mkdir(exist_ok=True)
 for name,items in [('blocks',rows),('audit',aud),('events',events)]:save(dest/(name+'.csv'),items)
 print(kind,len(jobs),len(rows),len(events),'DONE')
if __name__=='__main__':run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None)

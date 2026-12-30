"""Build frozen, auditable H162 replay inputs locally. No GPU."""
import sys,gzip,hashlib,os
from pathlib import Path
from collections import Counter,defaultdict
import orjson as js, pandas as pd
D=Path(__file__).resolve().parent
R=D.parents[2]/'out'
O=R/'h162_ext1'
O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as inv
sha=lambda b:hashlib.sha256(b).hexdigest()
refs={}
def src(h,k):
 d=R/f'h{h}_offline'
 digest=inv.hashed(d/k)
 assert digest=={l[66:]:l[:64] for l in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[k],(h,k)
 refs[f'H{h}:{k}']=digest
 return d/k
def lines(h,k):return map(js.loads,gzip.open(src(h,k)))
def get(h,k):return pd.read_csv(src(h,k),low_memory=False)
def dump(k,x):(O/k).write_bytes(js.dumps(x,option=js.OPT_INDENT_2))
def stream(f):return gzip.GzipFile(filename=str(O/f),mode='wb',mtime=0,compresslevel=5)
iv=get(144,'inventory.csv').set_index('key')
a=get(161,'all.csv.gz').query('family=="order"').set_index('id')
t=get(137,'timing.csv').set_index('id')
assert len(a)==len(t)==3670
train=get(157,'pairs.csv.gz')
assert len(train)==718
training=set(train.id)
m=get(156,'states.csv').set_index('row')
c=get(155,'cases.csv').fillna('')
assert len(c)==len(m)==366
ref=get(155,'inventory.csv')
q=defaultdict(list)
records=[];groups={};prompts={};teams=Counter()
meta={}
def add(item,pr,prefix,block,h,tok,prob):
 pos=len(pr)+len(prefix)
 assert len(block)==32 and pos%32==0 and pos>=0 and min(pr+prefix)>=0
 assert sorted(h)==[j for j,v in enumerate(block) if v==inv.MASK],(item,h,block)
 assert len(tok)==len(prob)==len(h) and len(set(h))==len(h) and item['L'] in h and item['R'] in h
 mode=item['mode']
 length=len(pr)-min(item.get("offset",0),0)
 key=sha(js.dumps([mode,length,pr,prefix,block]))
 item.update(job=key,expected=sha(js.dumps([h,tok,prob])))
 row=dict(mode=mode,true_prompt_length=length,uid=item['uid'],mask_id=inv.MASK,position_start=pos,prefill=(len(pr)//32)*32,prompt_ids=pr,prefix_ids=prefix,block_ids=block,hidden=h,tokens=tok,probs=prob,job=key)
 if key in groups:
  prev=groups[key];assert prev['uid']==row['uid'] and prev['hidden']==h
  if prev['tokens']!=tok or prev['probs']!=prob:teams['different_target']+=1
 else:groups[key]=row
 item.update(tokens=tok,probs=prob)
 records.append(item)
for x in lines(156,'inputs.jsonl.gz'):
 j=x['row'];u=m.loc[j];r=c.loc[j];l,b=x['positions']
 assert (r.uid,r['mode'],r.L,r.R,r.n)==(x['uid'],x['mode'],l,b,x['n'])
 row=dict(family='operand',id=j,arm='O',mode=x['mode'],uid=x['uid'],kind=r.kind,proof=x['prompt_proof'],platform=x['platform'],trace=x['source_sha'],n=x['n'],L=l,R=b,first=r['first'],truth=int(r.truth),prior=int(r.prior),post=str(r.post),written=str(r.written),pattern=r.pattern,dependent=int(u.dependent),actual=bool(r.actual_pair))
 add(row,x['prompt_ids'],x['prefix'],x['masked'],x['hidden'],x['tokens'],x['probs'])
for i,x,y in lines(137,'blocks.jsonl.gz'):
 r=t.loc[i];f=a.loc[i]
 assert r.uid==f.uid and f['mode']==r['mode'] and x[0][:2]==y[0][:2]
 for side,k,n,bv in [('A',r.left,r.ln,x),('B',r.right,r.rn,y)]:
  digest=iv.at[k,'sha']
  assert f[side+'_sha']==digest,(i,k,digest,f[side+'_sha'])
  q[digest].append((i,side,k,int(n),bv))
 assert x[0][3]==[r.A] and y[0][3]==[r.B]
seen=set();traces=set(q)|{x['trace'] for x in records}
with stream('traces.jsonl.gz') as dest:
 for part in ('native','edits'):
  catalog=get(155,part+'_catalog.csv').set_index('key')
  for key,uid,quant,source,blocks,checks in lines(155,part+'.jsonl.gz'):
   dig=catalog.at[key,'sha']
   if dig not in traces or dig in seen:continue
   seen.add(dig)
   dest.write(js.dumps([dig,key,uid,quant,blocks,checks])+b'\n')
   by={b:(v,ts) for b,v,ts in blocks}
   for i,side,k,n,bv in q.get(dig,[]):
    r=t.loc[i];f=a.loc[i]
    if k not in prompts:
     pr,proof,_=inv.prompt(k)
     assert sha(js.dumps(pr))==iv.at[k,'ids_sha'] and pr
     prompts[k]=pr,proof
    pr,proof=prompts[k];b=int(r.bl)
    assert quant==r['mode'] and uid==r.uid
    h,tok,prob=bv[0][:3]
    ids,ts=by[b]
    assert all(ts[j]>=n for j in h) and all(ts[j]<n for j in range(32) if j not in h)
    prefix=[val for start,v,_ in blocks if start<b for j,val in enumerate(v) if start+j>=0]
    assert len(prefix)==max(b,0)
    block=[inv.MASK if j in h else (ids[j] if j+b>=0 else pr[b+j]) for j in range(32)]
    uncut=pr[:len(pr)+min(0,b)]
    row=dict(family='fork',id=i,arm=side,uid=uid,mode=quant,trace=dig,n=n,kind=str(r.kind),platform=iv.at[k,'platform'],proof=proof,
      A=int(r.A),B=int(r.B),L=int(min(r.A,r.B)),R=int(max(r.A,r.B)),first='left' if bv[0][3][0]==min(r.A,r.B) else 'right',
      early=int(r.a_first==1 if side=='B' else r.b_first==1),change=int(r.a_changed if side=='B' else r.b_changed),
      pick=bool(f.pick),conflict=bool(f.conflict),strict=bool(f.strict),no_follow=bool(f.no_follow),primary=bool(f.primary),include=f.include,
      delta=int(f.delta) if f.include=='rated' else None,trained=i in training,origin=k,offset=b)
    add(row,uncut,prefix,block,h,tok,prob)
assert len(records)==7706 and seen==traces,(len(records),len(seen),len(traces))
for x in records:meta.setdefault(x['job'],set()).add(x['family'])
for k,v in groups.items():v['operand']='operand' in meta[k]
with stream('jobs.jsonl.gz') as f:
 for x in sorted(groups.values(),key=lambda z:(z['position_start']>1024,not z['operand'],z['uid'],z['position_start'],z['mode'],z['job'])):
  f.write(js.dumps(x)+b'\n')
with stream('records.jsonl.gz') as f:
 for x in sorted(records,key=lambda a:(a['family'],a['id'],a['arm'])):f.write(js.dumps(x,option=js.OPT_SERIALIZE_NUMPY)+b'\n')
for name in ['operand','fork']:
 sample=[v for k,v in groups.items() if name in meta[k]]
 print(name,len(sample),Counter(v['mode'] for v in sample),len(set(x['uid'] for x in sample)),sum(v['position_start']+32 for v in sample)*73728/2**30)
print('all',len(groups),len(seen),teams,Counter(v['mode'] for v in groups.values()),Counter(v['proof'] for v in records))
print('max positions',max(v['position_start'] for v in groups.values()))
dump('sources.json',refs)

import sys,json,gzip,hashlib,zipfile,csv,importlib,os
from pathlib import Path
from types import SimpleNamespace
out,att,rank=map(Path,sys.argv[1:4])
def sha(x):return hashlib.sha256(x).hexdigest()
src=(rank/'replay90.py').read_text()
assert sha(src.encode())=='90811f290fec574dbe784d8693b2a13098a6ae1cedcb6b9584404eec26296c2f'
def choose(x,arm):
 s,t,q,b,ch,h,z,p0,u,v=x
 assert q==[pos-s] and ch==b==[alt-s] and max(p0)<.9 and max(v)<.9
 j,k=h.index(q[0]),h.index(ch[0])
 assert z[j]==u[j]==15+old and z[k]==u[k]
 for arr,l in [(p0,j),(v,k)]:assert arr[l]>max(arr[:l]+arr[l+1:])
 return q if arm=='q_first' else ch
jobs=[]
for i,m,s,t,pos,alt,old,expected in [(64,'dllm_kvq',2023,2,2031,2032,0,4),(64,'qumix',4711,5,4734,4731,4,1),(2053,'qumix',2922,18,2953,2952,7,9)]:
 mode=m+'_k4v4'
 ref=rank/f'{i}_{mode}_bf_rank.json'
 a=json.loads(ref.read_bytes());tr=ref.with_suffix('.jsonl.gz')
 assert a['token_ids'][pos]==15+expected and a['mode']==mode and a['id']==i
 with gzip.open(tr) as f:
  seen={}
  for line in f:
   x=json.loads(line)
   if x[:2]==[s,t]:break
   for j in x[4]:
    assert a['token_ids'][x[0]+j]==x[6][x[5].index(j)]
    seen[x[0]+j]=True
  else:raise ValueError(ref)
 assert pos not in seen and alt not in seen
 print('Checked',i,m,'block',s,'step',t,'choices',choose(x,'q_first'),choose(x,'bf_first'))
 jobs.append((i,m,mode,ref,tr,a,s,t,pos,alt,old,expected))
if sys.argv[4]=='check':sys.exit()
assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
sys.path.insert(0,str(att))
import probe as p, torch
def record(take,args,check,start,step,n,run):
 block,turn=start-n,step+1
 q=p.ids_where(take);h=p.ids_where(args[1])
 z=args[2][0,h].tolist();pr=args[3][0,h].tolist()
 chosen=q;phase='native'
 if 'event' not in run:
  x=json.loads(next(archive))
  assert [block,turn,q,h,z,pr]==[x[k] for k in (0,1,2,5,6,7)],('state mismatch',block,turn)
  chosen=x[4];phase='common'
  if (block,turn)==(s,t):
   bt,bp,bs=check()
   assert [p.ids_where(bs),bt[0,h].tolist(),bp[0,h].tolist()]==[x[3],x[8],x[9]]
   chosen=choose(x,arm);phase='event'
   run['event']=x
   run['common_hash']=common.hexdigest()
  else:common.update(json.dumps(x).encode())
 run['changed']+=int(chosen!=q)
 log.write(json.dumps([block,turn,phase,q,chosen,h,z,pr])+'\n')
 for j in chosen:
  assert block+j not in run['tokens_by_pos']
  run['tokens_by_pos'][block+j]=z[h.index(j)]
  if block+j==pos:run['commit_step']=turn
 if chosen==q:return take
 mask=torch.zeros_like(take);mask[0,chosen]=True
 return mask
scope=dict(vars(p),record=record,SimpleNamespace=SimpleNamespace)
exec(compile(src,'replay90.py','exec'),scope)
cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
policy=p.read(p.KV/'policy.json')
model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
qm,params,cal=p.load_qumix()
rows=[]
for i,m,mode,ref,tr,a,s,t,pos,alt,old,expected in jobs:
 k=p.read(p.KV/f'kvq_{i}.json');prompt=k['meta']['prompt']
 item=p.read(p.QM/f'qumix_{i}.json') if m=='qumix' else k
 if m=='qumix':assert item['calibration_sha256']==cal and item['prompt_sha256']==sha(prompt.encode())
 else:assert item['meta']['policy_hash']==sha((p.KV/'policy.json').read_bytes())
 c=dict(id=i,mode=mode,gold=a['gold'],query_offsets=[])
 key=sha(Path(__file__).read_bytes()+Path(p.__file__).read_bytes()+tr.read_bytes()+ref.read_bytes()+prompt.encode()+json.dumps(item,sort_keys=True).encode())
 pair=[]
 for arm in ('q_first','bf_first'):
  dest=out/f'{i}_{mode}_{arm}.json';trace=dest.with_suffix('.jsonl.gz')
  if not dest.exists():
   print('Starting',dest.name)
   run=dict(name=arm,start=-1,step=-1,tokens_by_pos={},changed=0)
   common=hashlib.sha256()
   tmp=trace.with_suffix('.part')
   with gzip.open(tr) as archive,gzip.open(tmp,'wt',compresslevel=2) as log:
    _,_,r=scope['replay'](model,tok,gen,c,policy['policy'],qm,params,(item,prompt),branch=run)
   ids=run['tokens']
   assert 'event' in run and ids[:s]==a['token_ids'][:s] and len(ids)>pos
   if arm=='q_first':assert ids[pos]==15+old and run['commit_step']==t
   else:assert run['commit_step']>t
   tmp.replace(trace)
   r.update(id=i,mode=mode,arm=arm,key=key,block=s,step=t,pos=pos,alt=alt,commit_step=run['commit_step'],token=tok.decode([ids[pos]]),reference_digit=expected,context=tok.decode(ids[pos-32:pos+28]),gold=a['gold'],event=run['event'],common_hash=run['common_hash'],trace=trace.name,trace_hash=sha(trace.read_bytes()),ref=str(ref),token_ids=ids,text=tok.decode(ids,skip_special_tokens=True))
   tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False));tmp.replace(dest)
  r=p.read(dest)
  assert r['key']==key and r['arm']==arm and sha(trace.read_bytes())==r['trace_hash']
  pair.append(r)
  print('Verified',dest.name,'digit',r['token'],'step',r['commit_step'],'answer',r['pred'],'correct',r['correct'],'NFE',r['nfe'])
 x,y=pair
 assert x['common_hash']==y['common_hash'] and x['event']==y['event']
 row=dict(id=i,mode=mode,pos=pos,reference_digit=expected,gold=a['gold'],delta=int(y['correct'])-int(x['correct']))
 for r in pair:
  for field in ('token','commit_step','pred','correct','length','nfe','context','trace'):
   row[r['arm']+'_'+field]=r[field]
 rows.append(row)
 with (out/'results.tmp').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (out/'results.tmp').replace(out/'results.csv')
 print('Paired',len(rows),'/3',row)
with zipfile.ZipFile(out/'results.part','w',zipfile.ZIP_DEFLATED) as z:
 for pat in ('*.json','*.jsonl.gz','results.csv','h6.py'):
  for f in out.glob(pat):z.write(f,f.name)
(out/'results.part').replace(out/'results.zip')
(out/'FINISHED').write_text('6/6\n')
print('COMPLETE',out/'results.zip')

import sys,os,math,csv,json,hashlib,zipfile,importlib,gzip,shutil,time
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,median
O,A,R=map(Path,sys.argv[1:4]);B=O.parent
H=B/'dream_h17_recent32_margin01_24576_v1'
U=B/'dream_omni30_k4v4_h17_h21_24576_v1'
sys.path.insert(0,str(A))
import probe as p
import torch
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def enc(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def write(f,b):
 tmp=f.with_suffix(f.suffix+'.tmp');tmp.write_bytes(b);tmp.replace(f)
def freeze(f,b):
 if f.exists():assert f.read_bytes()==b,('changed input',f)
 else:write(f,b)
def table(name,v):
 if not v:return
 f=O/name;tmp=f.with_suffix('.tmp')
 with tmp.open('w',newline='',encoding='utf-8-sig') as h:
  w=csv.DictWriter(h,fieldnames=sorted(set().union(*(x.keys() for x in v))))
  w.writeheader();w.writerows(v)
 tmp.replace(f)
def lines(g):
 with gzip.open(g,'rt') as h:
  for line in h:yield json.loads(line)
def require_space():
 if shutil.disk_usage(O).free<2**31:raise RuntimeError('Less than 2 GiB free')
def cycle(t):
 for k in range(1,min(256,len(t)//3)+1):
  n=max(64,3*k)
  if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
 return 0
def onset(t):
 for end in range(256,len(t)+1):
  for k in range(1,min(256,end//3)+1):
   if t[end-1]!=t[end-1-k]:continue
   j=end-max(256,3*k)
   if t[j:end-k]==t[j+k:end]:
    while j and t[j-1]==t[j+k-1]:j-=1
    return j,end,k
 return None,None,None
def validate(x):
 h=x['hidden'];q=x['q'];ch=x['chosen'];pr=x['probs']
 assert h and q and ch and len(h)==len(x['tokens'])==len(pr) and set(q+ch)<=set(h)
 assert all(math.isfinite(a) for a in pr)
 gate=x['block']>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02
 assert gate==('local' in x),('gate',x['block'],x['step'])
 if gate:
  v=x['local_probs'];j=min(range(len(h)),key=lambda i:(-v[i],h[i]!=q[0],h[i]))
  margin=v[j]-max(y for i,y in enumerate(v) if i!=j)
  assert len(v)==len(h)==len(x['local_tokens']) and x['local']==h[j] and abs(margin-x['margin'])<1e-7
  assert ch==([h[j]] if margin>=.01 else q)
 else:assert ch==q
 return gate
def classify(x,t,prob,take):
 h=x['hidden'];q=x['q'];ch=x['chosen']
 assert len(h)==len(t)==len(prob) and all(math.isfinite(y) for y in prob) and take and set(take)<=set(h)
 order=sorted(range(len(h)),key=lambda j:(-prob[j],h[j] not in q,h[j]))
 k=len(q);top=sorted(h[j] for j in order[:k]);tie=k<len(h) and prob[order[k-1]]==prob[order[k]]
 z=dict(bf_tokens=t,bf_probs=prob,bf_native=take,bf_rank=top,tie=tie,count_changed=len(take)!=k,
        q_agrees=sorted(q)==top,h_agrees=sorted(ch)==top,gate='local' in x,swap=ch!=q)
 if k==1 and len(h)>1:
  u=q[0];v=ch[0];b=top[0]
  cat=('stay' if u==b else 'miss') if u==v else ('fixed' if v==b else 'spoiled' if u==b else 'other')
  z.update(category=cat,bf_top=b,bf_margin=prob[order[0]]-prob[order[1]],q_top=max(x['probs']),q_gap=max(x['probs'])-sorted(x['probs'])[-2],
    same_candidates=all(x['tokens'][h.index(j)]==t[h.index(j)] for j in {b,u,v}),
    bf_gain=prob[h.index(v)]-prob[h.index(u)])
 return z
def bands(x,z,j):
 if 'category' not in z:return []
 b=x['block'];top=z['q_top'];gap=z['q_gap']
 v=['single']
 if top<=.6 and b>=32:v.append('low')
 if z['gate']:
  v+=['gate','gate_tie' if z['tie'] else 'gate_strict','gate_before4k' if b<4096 else 'gate_after4k',
      'gate_p<=.4' if top<=.4 else 'gate_p<=.5' if top<=.5 else 'gate_p>.5',
      'gate_gap<=.01' if gap<=.01 else 'gate_gap>.01',
      'gate_hidden<=8' if len(x['hidden'])<=8 else 'gate_hidden<=16' if len(x['hidden'])<=16 else 'gate_hidden>16',
      'gate_same_tokens' if z['same_candidates'] else 'gate_diff_tokens']
  if j['onset'] is not None:
   a=j['onset']-b
   v.append('gate_at_or_after_repeat' if a<=0 else 'gate_last512' if a<=512 else 'gate_earlier')
  if x['local']!=x['q'][0] and not z['swap']:v.append('margin_rejected')
  if z['swap']:v.append('margin_010_015' if x['margin']<.015 else 'margin_ge015')
 elif b<32:v.append('prefix')
 elif top>.6:v.append('outside_conf')
 else:v.append('outside_gap')
 return v
def add(stats,x,z,j):
 for name in bands(x,z,j):
  c=stats[name];c[z['category']]+=1;c['n']+=1;c['swaps']+=int(z['swap']);c['ties']+=int(z['tie'])
  c['count_changed']+=int(z['count_changed']);c['q_match']+=int(z['q_agrees']);c['h_match']+=int(z['h_agrees'])
  c['local_match']+=int(x.get('local')==z['bf_top'])
  c['local_right_rejected']+=int(x.get('local')==z['bf_top'] and z['category']=='miss')
  c['gain_sum']+=z['bf_gain']
def metrics(c):
 v={k:c[k] for k in 'n swaps fixed spoiled other stay miss q_match h_match ties count_changed local_match local_right_rejected'.split()}
 assert v['fixed']+v['spoiled']+v['other']==v['swaps']
 v['net']=c['fixed']-c['spoiled']
 assert v['net']==c['h_match']-c['q_match']
 if c['n']:v['net_pp']=100*v['net']/c['n']
 if c['swaps']:
  v['fixed_pct']=100*c['fixed']/c['swaps'];v['spoiled_pct']=100*c['spoiled']/c['swaps'];v['mean_gain']=c['gain_sum']/c['swaps']
 return v
cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
source=O/'source';source.mkdir(exist_ok=True)
for path in [A/'probe.py',H/'extend17.py',U/'engine.py',U/'per_id.csv',U/'plan.json']:freeze(source/path.name,path.read_bytes())
protocol=dict(model=str(p.MODEL),revision=str(p.REV),code=sha(Path(__file__)),probe=sha(A/'probe.py'),torch=str(torch.__version__),cap=24576,block=32,threshold=.9,teacher='H17',tie='prefer Q then lower index')
freeze(O/'protocol.json',enc(protocol));sig=sha(O/'protocol.json')
modes=['qumix_k4v4','dllm_kvq_k4v4']
with (U/'per_id.csv').open(encoding='utf-8-sig') as h:grades={(int(x['id']),x['arm']):x for x in csv.DictReader(h)}
omni=read(U/'plan.json')
jobs=[];paths={};prompts={}
for ds,root,count in [('omni',U,30),('aime',H,83)]:
 sets=[]
 for m in modes:
  suf='_'+m+('_h17' if ds=='omni' else '')+'.json'
  files={int(f.name[:-len(suf)]):f for f in root.glob('*'+suf) if f.name[:-len(suf)].isdigit()}
  assert len(files)==count,(ds,m,len(files));sets.append(set(files))
  for i,f in sorted(files.items()):
   d=read(f);g=f.with_suffix('.jsonl.gz');key=f'{ds}_{i}_{m}';t=d['token_ids']
   assert int(d['id'])==i and len(t)==d['length']<=24576 and g.is_file()
   if ds=='aime':
    assert d['mode']==m and d['budget']==24576
    prompt=read(p.KV/f'kvq_{i}.json')['meta']['prompt']
    assert read(p.QM/f'qumix_{i}.json')['prompt_sha256']==p.digest(prompt.encode())
    c,h=int(d['control']),int(d['correct']);grade='aime'
   else:
    assert d['arm']==m+'_h17'
    prompt=omni[str(i)]['prompt'];a=grades[i,m+'_control'];b=grades[i,m+'_h17']
    c,h=int(a['correct']),int(b['correct']);grade=a['grade_status']+'/'+b['grade_status']
   ref=source/(key+'.json');tr=source/(key+'.jsonl.gz')
   if not ref.exists():freeze(ref,f.read_bytes())
   if not tr.exists():freeze(tr,g.read_bytes())
   assert sha(ref)==sha(f) and sha(tr)==d['trace_sha'],key
   paths[key]=(ref,tr);prompts[key]=prompt
   k=cycle(t);on,end,per=onset(t) if k else (None,None,None)
   jobs.append(dict(key=key,ds=ds,id=i,mode=m,source_sha=sha(ref),source_trace=d['trace_sha'],prompt_sha=p.digest(prompt.encode()),
    length=len(t),passes=int(d['passes']),checks=int(d['checks']),swaps=int(d['changed']),control=c,h17=h,grade=grade,
    outcome={(0,1):'recovered',(1,0):'lost',(0,0):'both_wrong',(1,1):'both_right'}[c,h],
    terminal=k,onset=on,detected=end,repeat_period=per))
  print('Source',ds,m,count,flush=True)
 assert sets[0]==sets[1]
jobs.sort(key=lambda j:(j['ds']!='omni',j['id'],j['mode']))
freeze(O/'plan.json',enc(jobs));freeze(source/'prompts.json',enc(prompts))
def files(j):return O/(j['key']+'.json'),O/(j['key']+'.jsonl.gz')
def check_source(j):
 f,g=paths[j['key']];t=read(f)['token_ids'];commits={};n=checks=swaps=0
 for n,x in enumerate(lines(g),1):
  checks+=validate(x);swaps+=x['chosen']!=x['q']
  for k in x['chosen']:
   pos=x['block']+k
   assert pos>=0 and pos not in commits
   commits[pos]=x['tokens'][x['hidden'].index(k)]
 assert (n,checks,swaps)==(j['passes'],j['checks'],j['swaps']),(j['key'],n,checks,swaps)
 assert all(commits.get(i)==v for i,v in enumerate(t)),j['key']
rows=[]
def report():
 out=[];details=[];groups=defaultdict(Counter)
 for d in rows:
  j=d['job'];out.append(dict(j,seconds=d['seconds'],gpu=d['gpu'],**{'gate_'+k:v for k,v in metrics(Counter(d['stats'].get('gate',{}))).items()}))
  for band,c in d['stats'].items():
   details.append(dict(key=j['key'],band=band,**metrics(Counter(c))))
   for ds in [j['ds'],'all']:
    for outcome in ['all',j['outcome']]:groups[ds,j['mode'],outcome,band].update(c)
 table('per_id.csv',out);table('per_id_bands.csv',details)
 table('groups.csv',[dict(ds=ds,mode=m,outcome=u,band=b,**metrics(c)) for (ds,m,u,b),c in sorted(groups.items())])
 msg=[f'Checked {len(rows)}/{len(jobs)} | remaining {len(jobs)-len(rows)} | BF16 on H17 states, cap 24576']
 for ds in ['omni','aime','all']:
  for m in modes:
   v=[x for x in out if x['mode']==m and ds in ('all',x['ds'])]
   if not v:continue
   c=metrics(groups[ds,m,'all','gate']);a=metrics(groups[ds,m,'all','gate_strict'])
   msg.append(f"{ds} {m} n={len(v)} gate={c['n']} swaps={c['swaps']} fixed={c['fixed']} spoiled={c['spoiled']} other={c['other']} missed={c['miss']} net={c['net']} strict_net={a['net']} ties={c['ties']}")
 msg+=['fixed/spoiled refer to BF16 rank agreement, not task correctness. missed = unchanged Q disagrees at gate.']
 write(O/'summary.txt',('\n'.join(msg)+'\n').encode());print(*msg,sep='\n',flush=True)
def verify(j):
 f,g=files(j);d=read(f)
 assert d['protocol']==sig and d['job']==j and d['trace_sha']==sha(g)
 assert d['passes']==j['passes'] and d['stats'].get('gate',{}).get('n',0)==j['checks']
 rows.append(d)
pending=[]
for i,j in enumerate(jobs,1):
 if files(j)[0].exists():verify(j)
 else:
  pending.append(j)
  if sys.argv[4]=='check':check_source(j)
 if i%20==0:print('Validated',i,'/',len(jobs),flush=True)
report()
if pending and sys.argv[4]=='check':
 print('CPU OK | pending BF passes',sum(j['passes'] for j in pending),flush=True);sys.exit()
@torch.inference_mode()
def replay(j,stream):
 key=j['key'];f,g=paths[key];t=read(f)['token_ids'];it=iter(lines(g))
 ids=tok(prompts[key],add_special_tokens=False,return_tensors='pt').input_ids.cuda()
 n=ids.shape[1];prefix=ids[0].tolist();commits={};stats=defaultdict(Counter)
 start=-1;step=passes=0;current=None;native=model.forward;select=gen._select_transfer_index
 def observe(block,**kw):
  nonlocal start,step,current
  s=int(kw['position_ids'][0,0]);b=s-n
  assert current is None,'unconsumed pass'
  if not kw['store_kv']:
   if start!=s:start,step=s,0
   step+=1
   x=next(it,None)
   assert x and (x['block'],x['step'])==(b,step),(key,b,step,'block drift')
   current=x
  # Each visible token, including committed cache blocks, must equal the recorded prefix.
  h=set(current['hidden']) if current is not None else set()
  values=block[0].tolist()
  for k,v in enumerate(values):
   pos=b+k
   if k in h:continue
   expected=prefix[s+k] if pos<0 else commits.get(pos)
   assert v==expected,(key,'visible token drift',pos,v,expected)
  return native(block,**kw)
 def capture(*args,**kw):
  nonlocal current,passes
  take=select(*args,**kw);hidden,words,probs=args[1:4];x=current
  assert x is not None
  passes+=1;h=x['hidden']
  assert h==p.ids_where(hidden),(key,passes,'mask drift')
  z=classify(x,words[0,h].tolist(),probs[0,h].tolist(),p.ids_where(take))
  add(stats,x,z,j)
  stream.write(enc(dict(n=passes,**x,**z))+b'\n')
  ch=x['chosen'];tokens=[x['tokens'][h.index(k)] for k in ch]
  for k,v in zip(ch,tokens):
   pos=x['block']+k
   assert pos>=0 and pos not in commits
   commits[pos]=v
  # Preserve only H17's recorded token values and positions for the next pass.
  words[0,ch]=words.new_tensor(tokens)
  forced=torch.zeros_like(take);forced[0,ch]=True
  current=None
  return forced
 model.forward=observe;gen._select_transfer_index=capture
 try:
  result=model.block_diffusion_generate(input_ids=ids,max_new_tokens=24576,block_length=32,
   temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
 finally:
  model.forward=native;gen._select_transfer_index=select
 assert current is None and next(it,None) is None and passes==j['passes'],(key,'pass mismatch',passes)
 out=result.sequences[0,n:].tolist()
 eos=model.config.eos_token_id;stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
 out=out[:next((i for i,v in enumerate(out) if v in stops),len(out))]
 assert out==t and all(commits.get(i)==v for i,v in enumerate(t)),(key,'output drift',len(out),len(t))
 assert stats['gate']['n']==j['checks'] and stats['gate']['swaps']==j['swaps']
 return dict(passes=passes,nfe=int(result.nfe),stats=stats,output_sha=hashlib.sha256(enc(out)).hexdigest())
if pending:
 assert sys.argv[4]=='run' and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
 assert torch.cuda.device_count()==1
 model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
 assert not getattr(model.config,'use_sliding_window',False)
 gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
 freeze(source/'generation_utils.py',Path(gen.__file__).read_bytes())
 for j in pending:
  require_space();f,g=files(j);tmp=g.with_suffix('.part')
  start=time.monotonic();torch.cuda.reset_peak_memory_stats()
  print('Starting',j['key'],'passes',j['passes'],'checks',j['checks'],flush=True)
  with gzip.open(tmp,'wb',compresslevel=2) as stream:d=replay(j,stream)
  assert sum(1 for _ in lines(tmp))==j['passes']
  d.update(job=j,protocol=sig,trace_sha=sha(tmp),seconds=time.monotonic()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated())
  tmp.replace(g);write(f,enc(d));verify(j);report()
assert len(rows)==len(jobs)==226
require_space();tmp=O/'h35.part';archive=O/'h35.zip';manifest={}
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
 for f in sorted(O.rglob('*')):
  if f.is_file() and f.suffix in ('.csv','.json','.gz','.py','.sh','.log','.txt'):
   name=f.relative_to(O).as_posix();data=f.read_bytes();manifest[name]=hashlib.sha256(data).hexdigest()
   z.writestr(name,data,compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
 z.writestr('manifest.json',enc(manifest))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
tmp.replace(archive);checksum=sha(archive)
write(O/'h35.zip.sha256',(checksum+'  h35.zip\n').encode())
write(O/'FINISHED',enc(dict(checked=len(rows),sha256=checksum)))
print('COMPLETE',archive,checksum)

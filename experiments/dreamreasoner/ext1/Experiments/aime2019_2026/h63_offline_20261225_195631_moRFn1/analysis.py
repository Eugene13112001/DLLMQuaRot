import os,sys,io,csv,gzip,zipfile,hashlib,json,re,math,struct
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
M=['qumix_k4v4','dllm_kvq_k4v4']
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
def sha(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(n,rows):
 with (O/(n+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def shape(x):
 a=[]
 while isinstance(x,list):
  a.append(len(x))
  if not x:break
  x=x[0]
 return str(a)+type(x).__name__
pat=re.compile(r'hidden|activat|embed|resid|last_layer|layer_output|representation|pre_?head|pre_?logit|tensor|hidd|^hs$|^h[0-9]*$',re.I)
def vector(v):
 return isinstance(v,list) and len(v)>=128 and all(type(x) in (float,int) and math.isfinite(x) for x in v)
def matrix(v):
 return isinstance(v,list) and bool(v) and vector(v[0]) and all(vector(x) and len(x)==len(v[0]) for x in v)
def inspect(v,k=''):
 if isinstance(v,dict):
  for key,x in v.items():yield from inspect(x,k+'.'+key)
 elif isinstance(v,list) and v and isinstance(v[0],(dict,list)):
  if matrix(v):yield k,shape(v)
  else:
   for x in v:yield from inspect(x,k+'[]')
 elif pat.search(k.rsplit('.',1)[-1]) or vector(v):yield k,shape(v)
def read(b):return gzip.GzipFile(fileobj=io.BytesIO(b))
a=D/'h35.zip';digest=sha(a)
assert digest=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
assert json.loads((D/'FINISHED').read_bytes())==dict(checked=226,sha256=digest)
print('CPU H63 H35',digest,sys.version,np.__version__)
rows=[];events=[];schema=Counter();candidates=Counter();storage=[];issues=[];external=[];code=[]
# A hidden position index is not an activation. Only explicit Q fields with aligned matrices are candidates.
fields=('q_hidden_states','quant_hidden_states','q_last_hidden_state','quant_last_hidden_state')
with zipfile.ZipFile(a) as z:
 sums=json.loads(z.read('manifest.json'))
 def get(n):
  b=z.read(n);assert hashlib.sha256(b).hexdigest()==sums[n],n
  return b
 for n in ('plan.json','protocol.json','source/prompts.json','manifest.json'):
  (O/n.replace('/','_')).write_bytes(get(n) if n!='manifest.json' else z.read(n))
 for n in sums:
  if n.endswith('.py'):
   for i,line in enumerate(get(n).decode(errors='replace').splitlines(),1):
    if re.search('hidden_states|output_hidden|ids_where|torch.save|np.save|register_forward_hook|last_hidden',line):
     code.append(dict(file=n,line=i,text=line[:500]))
 jobs=json.loads(get('plan.json'));prompts=json.loads(get('source/prompts.json'));sig=sums['protocol.json']
 assert len(jobs)==len({j['key'] for j in jobs})==226
 for num,j in enumerate(jobs,1):
  k=j['key'];m=j['mode'];d=j['ds']
  meta=dict(key=k,mode=m,ds=d,id=j['id'])
  src='source/'+k;h=json.loads(get(src+'.json'));u=json.loads(get(k+'.json'))
  assert u['job']==j and u['protocol']==sig and u['trace_sha']==sums[k+'.jsonl.gz']
  assert j['source_trace']==sums[src+'.jsonl.gz'] and j['source_sha']==sums[src+'.json']
  assert isinstance(prompts[k],str) and isinstance(h['token_ids'],list)
  for role,obj in [('H17_meta',h),('H35_meta',u)]:
   for name,v in obj.items():
    schema[m,role,name,shape(v)]+=1
    if name!='token_ids':
     for path,sh in inspect(v,name):candidates[m,role,path,sh]+=1
  c=Counter();last={};start=len(events)
  with read(get(src+'.jsonl.gz')) as source,read(get(k+'.jsonl.gz')) as teacher:
   for i,line in enumerate(teacher,1):
    x=json.loads(line);s=json.loads(next(source))
    assert x['n']==i and all(x[t]==v for t,v in s.items()),(k,i)
    hidden=x['hidden'];assert len(hidden)==len(x['probs'])==len(x['tokens']) and all(type(t)==int and 0<=t<32 for t in hidden)
    assert len(set(hidden))==len(hidden) and set(x['chosen']+x['q'])<=set(hidden)
    c['passes']+=1
    for name,v in x.items():
     role='H17' if name in s else 'H35_extra'
     schema[m,role,name,shape(v)]+=1
     if name!='hidden' and (pat.search(name) or isinstance(v,dict) or isinstance(v,list) and (len(v)>=128 or v and isinstance(v[0],(list,dict)))):
      for path,sh in inspect(v,name):candidates[m,role,path,sh]+=1
    if not x['gate']:continue
    q,=x['q'];l=x['local'];bf=x['bf_top']
    assert {q,l,bf}<=set(hidden)
    valid=[name for name in fields if name in s and matrix(s[name]) and len(s[name]) in (len(hidden),32)]
    flags=dict(check=True,proposal=q!=l,directional=q!=l and bf in (q,l),accepted=q!=x['chosen'][0])
    for name,yes in flags.items():
     if not yes:continue
     c[name]+=1;c[name+'_positions']+=len(hidden)
     if valid:c[name+'_candidate']+=1
     else:
      c[name+'_uncovered']+=1;last[name]=i;c[name+'_uncovered_positions']+=len(hidden)
    events.append(dict(**meta,pass_id=i,block=x['block'],step=x['step'],q=q,local=l,bf=bf,h17=x['chosen'][0],tie=x['tie'],hidden_count=len(hidden),positions=json.dumps(hidden),**flags,candidate_fields='|'.join(valid),need_if_no_sidecar=int(not valid)))
   assert next(source,None) is None
  assert c['passes']==j['passes']==u['passes'] and c['check']==j['checks'] and c['accepted']==j['swaps']
  rows.append(dict(**meta,source_sha=j['source_trace'],teacher_sha=u['trace_sha'],**{v:c[v] for v in ['passes','accepted']},**{v+suffix:c[v+suffix] for v in ('check','proposal','directional') for suffix in ('','_candidate','_uncovered','_positions','_uncovered_positions')},**{v+'_prefix_passes':last.get(v,0) for v in ('check','proposal','directional')}))
  if num%20==0:print('Verified',num,'/226')
assert sum(r['passes'] for r in rows)==756531 and len(events)==31138
assert len({(r['ds'],r['id']) for r in rows})==113
assert [sum(r['proposal'] for r in rows if r['mode']==m) for m in M]==[5958,5170]
assert sum(r['directional'] for r in rows)==10002
save('per_trace',rows);save('checks',events);save('proposals',[r for r in events if r['proposal']])
save('schema',[dict(mode=m,origin=o,field=n,shape=s,count=v) for (m,o,n,s),v in schema.items()])
save('suspect_fields',[dict(mode=m,origin=o,field=n,shape=s,count=v) for (m,o,n,s),v in candidates.items()])
save('writer_evidence',code)
print('Verified 226 trace pairs, 756531 passes. Suspect fields',len(candidates))
tot=[]
for mode in M+['all']:
 for dataset in ['aime','omni','all']:
  rr=[r for r in rows if mode in ('all',r['mode']) and dataset in ('all',r['ds'])]
  for scope in ('check','proposal','directional'):
   def total(s):return sum(r[scope+s] for r in rr)
   tt=[r for r in rr if r[scope+'_uncovered']]
   row=dict(mode=mode,ds=dataset,scope=scope,n=total(''),candidate=total('_candidate'),uncovered=total('_uncovered'),traces=len(tt),ids=len({(r['ds'],r['id']) for r in tt}),prefix_passes=total('_prefix_passes'),all_hidden_vectors=total('_uncovered_positions'),pair_vectors=2*total('_uncovered') if scope!='check' else '')
   tot.append(row)
   if dataset=='all':print(mode,scope,'n',row['n'],'candidate',row['candidate'],'uncovered',row['uncovered'],'traces',len(tt),'prefix passes',row['prefix_passes'])
   for width in (2048,3584,4096):
    for typ,num in [('all_hidden',row['all_hidden_vectors']),('pair',row['pair_vectors'])]:
     if num!='':storage.append(dict(mode=mode,ds=dataset,scope=scope,layout=typ,width_assumed=width,vectors=num,MiB_per_layer_BF16=round(num*width*2/2**20,3)))
save('coverage',tot);save('storage',storage)

print('Scanning project output and local scratch for tensor sidecars')
ext={'.pt','.pth','.safetensors','.npy','.npz','.h5','.hdf5','.bin','.mmap','.pkl','.zarr','.arrow','.parquet','.tensor','.bf16','.fp16'}
def probe(path):
 if path.suffix=='.npz':
  with zipfile.ZipFile(path) as a:return ','.join(a.namelist()[:100])[:1500]
 if path.suffix=='.npy':
  with path.open('rb') as f:
   v=np.lib.format.read_magic(f)
   return str((np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f))
 if path.suffix=='.safetensors':
  with path.open('rb') as f:
   size=int.from_bytes(f.read(8),'little')
   if size<=8*2**20:return str([(k,v.get('shape')) for k,v in json.loads(f.read(size)).items() if isinstance(v,dict)][:40])[:1500]
 return ''
def relevant(n):
 return Path(n).suffix.lower() in ext or re.search('hidden|activation|last_layer|residual_stream|prehead|pre_head',Path(n).name,re.I)
def err(e):issues.append(dict(error=str(e)))
roots=[Path.cwd().parent,Path('/tmp')/('evgeniystep-dream-'+str(os.getuid())+'-v1')]
for root in roots:
 if not root.is_dir():print('Root absent',root);continue
 print('Root',root)
 for folder,dirs,files in os.walk(root,onerror=err):
  dirs[:]=[d for d in dirs if d not in ('venv','.venv','.git','__pycache__','python_deps') and Path(folder)/d!=O]
  for n in files:
   f=Path(folder)/n
   if f.is_symlink():continue
   try:
    if relevant(n):
     rec=dict(path=str(f),member='',bytes=f.stat().st_size,header='');external.append(rec);rec['header']=probe(f)
    elif n.endswith('.zip'):
     with zipfile.ZipFile(f) as z:
      for member in z.infolist():
       if relevant(member.filename):external.append(dict(path=str(f),member=member.filename,bytes=member.file_size,header=''))
   except Exception as e:issues.append(dict(path=str(f),error=repr(e)))
save('sidecars',external);save('issues',issues)
hits=[r for r in external if pat.search(r['header']+' '+r['path']+' '+r['member'])]
save('sidecars_priority',hits)
print('Tensor/file candidates',len(external),'priority',len(hits),'scan issues',len(issues))
for v in hits[:6]:print(v['path'],v['member'][:100],v['header'][:120])
print('Estimates assume no matching external tensors. Explicit Q arrays are candidates pending model/layer/alignment review. Inspect suspect_fields.csv and sidecars_priority.csv. No external file counted as verified coverage.')
print('check = rank every hidden position at all H35 gates. proposal = Q vs local (local still required). directional = BF chose one of the proposed pair. Prefix counts are sequential trace passes through last missing event, not GPU time or minimum forwards. Widths are scenarios, not measured.')
print('BF labels are from frozen H17 histories. Only H35 and embedded H17 inspected exhaustively. External scan uses filenames and selected headers only. No model or generation.')



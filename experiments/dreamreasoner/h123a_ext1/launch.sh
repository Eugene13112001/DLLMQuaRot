(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo 'Need evgeniystep@ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
o="$b/dream_h123a_repair_24576_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
locks="$HOME/.cache/dream_aime/gpu_locks"
test -x "$py"
for f in dream_h94_deferred_24576_v1/h94.zip dream_h35_bf_audit_24576_v1/h35.zip dream_attention_commit_0db22f27bf38/probe.py; do
 [[ -s "$b/$f" ]] || { echo "Missing $b/$f";exit 1; }
done
df -hP "$b"
(( $(df -B1 --output=avail "$b" | tail -1) >= 21474836480 )) || { echo "Disk reserve 20 GiB"; exit 75; }
mkdir -p "$o/results" "$locks"
exec 9>>"$o/queue.lock"
flock -n 9 || { echo "H123-A active in $o"; if [[ -s "$o/summary.txt" ]]; then cat "$o/summary.txt"; fi; exit 0; }
if [[ -f "$o/FINISHED" ]]; then (cd "$o"; sha256sum -c FINISHED; cat summary.txt); exit 0; fi
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
w=$(mktemp -d "$o/launch_XXXXXX")
cat > "$w/worker.py" <<'PY123'
import os,sys,hashlib,copy,json,zipfile,gzip,shutil,tempfile,csv,time,re,io,importlib,signal,math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
O=Path(__file__).resolve().parent
B=O.parent
R=O/'results'
H=B/'dream_h82a_fullbf_order_4layers_24576_v1'
P=B/'dream_attention_commit_0db22f27bf38'
CAP=24576
def guard():
 if shutil.disk_usage(O).free<20*2**30:raise SystemExit(75)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(a):return json.dumps(a,separators=(',',':'),allow_nan=False).encode()
def sig(a):return sha(enc(a))
def put(f,b):
 t=f.with_name('.'+f.name+'.tmp')
 with t.open('wb') as g:
  g.write(b);g.flush();os.fsync(g.fileno())
 os.replace(t,f)
def freeze(f,b):
 if f.exists():assert f.read_bytes()==b,f
 else:put(f,b)
def read(f):return json.loads(f.read_bytes())
def digest(f):
 with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
def commit(run,b,s,q,h,t,pred):
 j=run['job'];arm=run['arm'];left=arm in 'AE'
 run['passes']+=1
 i=run['passes'];n=run['fork']
 assert q and set(q)<=set(h) and len(h)==len(t)==len(pred)
 ch=q
 if i<n:
  ch=j['prior'].get(str(i),q)
 elif i==n:
  assert (b,s,q)==(j['block'],j['step'],[j['A']]),('fork position drift',i,b,s,q)
  assert j['state']==sig([sorted(run['tokens_by_pos'].items()),b,s,q,h,t,pred]),('fork state drift',j['fid'])
  assert [t[h.index(j[k])] for k in ('A','B')]==[j['ta'],j['tb']]
  ch=[j['A' if left else 'B']]
 assert ch and set(ch)<=set(h)
 written=[t[h.index(x)] for x in ch]; forced=False
 if i<=n:
  stepdata=[b,s,q,ch,h,t,pred,written] if i<n else [b,s,q,h,t,pred]
  assert stepdata==reference_history[j['fid']][i-1],('H123 prefix drift',j['fid'],arm,i)
 if i>=n and 'lock' not in run:
  assert b==j['block'],('uncommitted delayed position',j['fid'])
  pos=j['B' if left else 'A'];value=j['tb' if left else 'ta']
  run['path'].append([b,s,q,ch,h,t,pred])
  if pos in ch:
   natural=written[ch.index(pos)]
   assert i>n
   if not left:assert natural==j['va']
   fingerprint=sig(run['path'])
   if not left:assert fingerprint==j['Bpath']
   if left:
    other=getmeta(j,'E' if arm=='A' else 'A')
    if other:assert fingerprint==other['path'] and natural==other['natural'],('post-fork drift',j['fid'],arm)
   forced=arm in 'CE' and value!=natural
   if forced:written[ch.index(pos)]=value
   run['lock']=dict(delay=i-n,pos=pos,original=value,natural=natural,written=written[ch.index(pos)],forced=forced,path=fingerprint)
 for x,v in zip(ch,written):
  assert b+x>=0 and b+x not in run['tokens_by_pos']
  run['tokens_by_pos'][b+x]=v
 if ch!=q:run['changed']+=1
 return dict(n=i,block=b,step=s,hidden=h,tokens=t,probs=pred,q=q,chosen=ch,written=written,forced=forced)
def record(take,args,check,start,step,n,run):
 if run['passes']%32==0:guard()
 hidden,ids,prob=args[1:4]
 h=p.ids_where(hidden)
 a=commit(run,start-n,step+1,p.ids_where(take),h,ids[0,h].tolist(),prob[0,h].tolist())
 if a['forced']:
  lock=run['lock']
  ids[0,lock['pos']]=lock['written']
 run['trace'].write(enc(a)+b'\n')
 if a['q']==a['chosen']:return take
 z=torch.zeros_like(take);z[0,a['chosen']]=True
 return z
def start(j,arm):
 return dict(job=j,arm=arm,start=-1,step=-1,fork=j['n'],changed=0,passes=0,tokens_by_pos={},path=[])
def load():
 global p,torch,scope,pr,prompts,policy,proto
 guard()
 jobs=pr['plan']
 assert len(jobs)==37 and len({j['fid'] for j in jobs})==37 and len({j['uid'] for j in jobs})==26
 assert Counter(j['mode'] for j in jobs)=={'qumix_k4v4':18,'dllm_kvq_k4v4':19}
 zf=B/'dream_h35_bf_audit_24576_v1'/'h35.zip'
 assert digest(zf)==pr['h35']
 z=zipfile.ZipFile(zf)
 assert (P/'probe.py').read_bytes()==z.read('source/probe.py')
 sys.path.insert(0,str(P))
 import probe as p
 import torch
 old=json.loads(z.read('protocol.json'))
 assert old['revision']==str(p.REV) and old['model']==str(p.MODEL) and old['cap']==CAP
 assert digest(p.QM/'calibration_k4v4.pt')==pr['calibration'] and digest(p.KV/'policy.json')==pr['policy']
 policy=p.read(p.KV/'policy.json')
 assert policy['v_bits']==4
 prompts=json.loads(z.read('source/prompts.json'))
 for j in jobs:
  k=j['key']
  if k not in prompts:
   assert j['uid']=='aime/2006'
   prompts[k]=read(p.KV/'kvq_2006.json')['meta']['prompt']
 freeze(O/'prompts.json',enc({j['key']:prompts[j['key']] for j in jobs}))
 e=(O/'engine94.py').read_text()
 freeze(O/'generation_utils.py.txt',z.read('source/generation_utils.py'))
 scope=dict(vars(p),p=p,math=math,json=json,SimpleNamespace=SimpleNamespace,copy=copy,record=record)
 exec(compile(e,'engine94.py','exec'),scope)
 return jobs
def box(text,gold):
 last=text.rsplit('\\boxed',1)
 if len(last)<2:return None,None
 m=re.match(r'\s*\{\s*([+-]?[0-9]{1,14})\s*\}',last[1])
 if not m:return None,None
 a=int(m[1]);return a,int(a in gold)
def finish(d,j,arm,r,res,kind,tm):
 guard()
 assert 'lock' in r and res['length']==len(res['token_ids'])<=CAP
 trace=d/'trace.jsonl.gz'
 with gzip.open(trace,'rb') as g:
  assert sum(1 for _ in g)==r['passes']
 res['text']=tok.decode(res['token_ids'],skip_special_tokens=False)
 pred,score=box(res['text'],j['gold'])
 put(d/'result.json',enc(res))
 meta=dict(fid=j['fid'],uid=j['uid'],mode=j['mode'],arm=arm,kind=kind,proto=proto,fork=r['fork'],passes=r['passes'],length=res['length'],eos=res['eos'],pred=pred,boxed_correct=score,prior_grade=j['ref_grade'] if kind=='ref' else None,seconds=round(time.monotonic()-tm,3),trace_sha=digest(trace),result_sha=digest(d/'result.json'),**r['lock'])
 publish(d,meta)
def target(j,arm):return R/(j['fid']+'_'+arm)
def publish(d,m):
 put(d/'meta.json',enc(m));put(d/'DONE',digest(d/'meta.json').encode())
 d.rename(target(m,m['arm']))
def getmeta(j,arm):
 d=target(j,arm)
 if not d.exists():return None
 assert digest(d/'meta.json')==(d/'DONE').read_text()
 m=read(d/'meta.json')
 assert m['proto']==proto and (m['fid'],m['arm'])==(j['fid'],arm)
 assert m['result_sha']==digest(d/'result.json') and m['trace_sha']==digest(d/'trace.jsonl.gz')
 return m
def temp():return Path(tempfile.mkdtemp(dir=R,prefix='.partial_'))
def report(jobs,done):
 rows=list(done.values())
 if rows:
  f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows);put(O/'per_id.csv',f.getvalue().encode())
 c=Counter(x['kind'] for x in rows)
 lines=[f'H123-A {len(rows)}/148 | remaining slots {148-len(rows)} | {dict(c)}',f'New generations {c["generated"]} | Complete quartets {sum(all((j["fid"],a) in done for a in "ABCE") for j in jobs)}/37']
 pairs=[]
 for mode in ('qumix_k4v4','dllm_kvq_k4v4'):
  for l,r in ['BC','AB','AE','EC']:
   vals=Counter()
   for j in jobs:
    if j['mode']!=mode:continue
    a,b=[done.get((j['fid'],x)) for x in [l,r]]
    if not a or not b:continue
    if l+r in ('BC','AE'):assert a['path']==b['path'] and a['natural']==b['natural']
    x,y=a['boxed_correct'],b['boxed_correct']
    k='review' if None in [x,y] else 'gain' if y>x else 'loss' if y<x else 'same'
    vals[k]+=1
    pairs.append(dict(mode=mode,uid=j['uid'],fid=j['fid'],comparison=l+r,left=x,right=y,outcome=k,forced_right=b['forced']))
   lines.append(f'{mode} {l}->{r} pairs={sum(vals.values())} {dict(vals)}')
 if pairs:
  f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(pairs[0]))
  w.writeheader();w.writerows(pairs);put(O/'pairs.csv',f.getvalue().encode())
 lines.append('Selected forks only. Diagnostic last boxed integer, review missing or noninteger. No population accuracy estimate.')
 put(O/'summary.txt',('\n'.join(lines)+'\n').encode())
 print(time.ctime(),lines[0],flush=True)
def finalize():
 guard()
 files=[O/x for x in ['worker.py','engine94.py','plan.json','prompts.json','protocol.json','generation_utils.py.txt','per_id.csv','pairs.csv','summary.txt','H94_protocol.json','reuse.json','queue.sh']]
 files+=sorted(f for f in R.glob('*/*') if f.is_file() and not f.parent.name.startswith('.'))
 assert len(files)==12+4*148
 guard()
 if shutil.disk_usage(O).free<20*2**30+sum(f.stat().st_size for f in files)+2**24:raise SystemExit(75)
 put(O/'SHA256.txt',''.join(digest(f)+'  '+f.relative_to(O).as_posix()+'\n' for f in files).encode())
 a=O/'h123a.zip';t=O/'.h123a.tmp'
 with zipfile.ZipFile(t,'w',allowZip64=True) as z:
  for f in files+[O/'SHA256.txt']:
   guard();z.write(f,f.relative_to(O).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.gz' else zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(t) as z:assert z.testzip() is None
 t.replace(a)
 put(O/'FINISHED',(digest(a)+'  h123a.zip\n').encode())
 print((O/'summary.txt').read_text(),(O/'FINISHED').read_text())
def alias(j,arm,base,done):
 m=done[j['fid'],base]
 assert m['natural']==m['original'] and not m['forced']
 d=temp()
 for f in ['result.json','trace.jsonl.gz']:os.link(target(j,base)/f,d/f)
 publish(d,dict(m,arm=arm,kind='identical_'+base,seconds=0))
 done[j['fid'],arm]=getmeta(j,arm)
ARCHIVE_SHA='0efb1cb75f896c7e6c00e3d78d5502eef67cd010b2a2dc533e300384b1fc399c'
OLD=B/'dream_h94_deferred_24576_v1'/'h94.zip'
def rows(raw):
 with gzip.open(io.BytesIO(raw),'rb') as f:
  for line in f:
   a=json.loads(line)
   if type(a)==list:b,s,q,c,h,t,pred=[a[i] for i in [0,1,2,4,5,6,7]]
   else:b,s,q,c,h,t,pred=[a[k] for k in 'block step q chosen hidden tokens probs'.split()]
   w=[t[h.index(i)] for i in c] if type(a)==list else a.get('written',a.get('committed_tokens',[t[h.index(i)] for i in c]))
   yield [b,s,q,c,h,t,pred,w]
def history(trace,n):
 import itertools
 a=list(itertools.islice(rows(trace),n))
 assert len(a)==n
 b,s,q,c,h,t,pred,w=a[-1]
 return a[:-1]+[[b,s,q,h,t,pred]]
def getfile(j,a,f):return 'results/'+j['fid']+'_'+a+'/'+f
def archive(source):
 global proto,pr,oldproto,prompts,paths,reference_history
 guard()
 assert digest(source)==ARCHIVE_SHA,('unexpected H94 archive',source)
 paths={};reference_history={};needs=Counter()
 with zipfile.ZipFile(source) as z:
  m={s[66:]:s[:64] for s in z.read('SHA256.txt').decode().splitlines()}
  assert len(m)==601
  for k in m:assert sha(z.read(k))==m[k],k
  for f in ['engine94.py','plan.json','prompts.json','generation_utils.py.txt']:
   freeze(O/f,z.read(f))
  oldproto=json.loads(z.read('protocol.json'))
  freeze(O/'H94_protocol.json',z.read('protocol.json'))
  assert oldproto['cap']==CAP and oldproto['temperature']==0
  pr=read(O/'plan.json');jobs=pr['plan'];prompts=read(O/'prompts.json')
  assert len(jobs)==len({j['fid'] for j in jobs})==37
  proto=sig([ARCHIVE_SHA,digest(O/'worker.py'),CAP,'H123A'])
  freeze(O/'protocol.json',enc(dict(sha=proto,source_sha=ARCHIVE_SHA,cap=CAP,block=32,version='H123A',base=oldproto,criterion='exact B decisions through pre-fork, native after single choice; E fixes initial B')))
  for j in jobs:
   fid=j['fid'];hh={};old={}
   for arm in 'ABCE':
    def grab(f):return z.read(getfile(j,arm,f))
    meta=grab('meta.json');a=json.loads(meta);old[arm]=a
    assert sha(meta)==grab('DONE').decode().strip()
    assert a['fid']==fid and a['arm']==arm and a['proto']==oldproto['sha']
    assert a['trace_sha']==m[getfile(j,arm,'trace.jsonl.gz')] and a['result_sha']==m[getfile(j,arm,'result.json')]
    hh[arm]=history(grab('trace.jsonl.gz'),a['fork'])
   n=j['n'];assert n==old['B']['fork'] and hh['B']==hh['C']
   ref=hh['B'];reference_history[fid]=ref
   assert {str(i):u[3] for i,u in enumerate(ref[:-1],1) if u[2]!=u[3]}==j['prior']
   keep=[arm for arm in 'ABCE' if hh[arm]==ref]
   assert 'B' in keep and 'C' in keep and ('A' not in keep or 'E' in keep)
   if 'A' not in keep:needs[j['mode']]+=1
   if 'E' not in keep:assert 'A' not in keep and not old['E']['forced']
   paths[fid]=dict(uid=j['uid'],mode=j['mode'],fork=n,history=sig(ref),reuse=keep)
   for arm in keep:
    guard()
    if getmeta(j,arm):continue
    a=old[arm];d=temp()
    for f in ['result.json','trace.jsonl.gz']:put(d/f,z.read(getfile(j,arm,f)))
    publish(d,dict(a,proto=proto,kind='H94_'+a['kind']))
 assert sorted(needs.values())==[8,8] and sum('E' not in x['reuse'] for x in paths.values())==3
 freeze(O/'reuse.json',enc(paths))
 return jobs
def audited(j,arm):
 m=getmeta(j,arm)
 if not m:return
 d=target(j,arm);r=read(d/'result.json')
 assert m['length']==r['length']==len(r['token_ids'])<=CAP
 assert m['fork']==j['n'] and (m['uid'],m['mode'])==(j['uid'],j['mode'])
 assert history((d/'trace.jsonl.gz').read_bytes(),m['fork'])==reference_history[j['fid']]
 assert m['pos']==j['B' if arm in 'AE' else 'A']
 assert m['original']==j['tb' if arm in 'AE' else 'ta']
 assert m['written']==(m['original'] if arm in 'CE' else m['natural'])
 assert m['forced']==(m['written']!=m['natural'])
 return m
def checkall(jobs,done):
 for j in jobs:
  for arm in 'ABCE':
   m=audited(j,arm)
   if not m:continue
   run=start(j,arm)
   for idx,(b,s,q,c,h,t,pred,written) in enumerate(rows((target(j,arm)/'trace.jsonl.gz').read_bytes()),1):
    a=commit(run,b,s,q,h,t,pred)
    assert a['chosen']==c and a['written']==written,(j['fid'],arm,idx)
   assert run['passes']==m['passes'] and all(m[x]==v for x,v in run['lock'].items())
   res=read(target(j,arm)/'result.json')
   assert all(run['tokens_by_pos'][i]==v for i,v in enumerate(res['token_ids']))
   done[j['fid'],arm]=m
def execute(action,old=OLD):
 global tok
 jobs=archive(old);done={}
 for j in jobs:
  for arm in 'ABCE':
   m=audited(j,arm)
   if m:done[j['fid'],arm]=m
 for j in jobs:
  fid=j['fid'];a=done.get((fid,'A'))
  if a and (fid,'E') not in done and a['natural']==a['original']:alias(j,'E','A',done)
 report(jobs,done)
 if action=='prepare':
  print('Validating reused records and all completed continuations')
  checkall(jobs,done)
  print('H123-A CPU OK',len(done),'of 148. Plan: 16 A + 0-3 E. No H94 changes.')
 if len(done)<148 and action=='prepare':return
 if len(done)<148:
  assert action=='run'
  load()
  assert str(torch.__version__)==oldproto['torch'],('H94 torch mismatch',torch.__version__)
  cfg=dict(revision=p.REV,trust_remote_code=True,local_files_only=True)
  tok=p.AutoTokenizer.from_pretrained(p.MODEL,**cfg)
  assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
  assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name(0)
  model=p.AutoModelForCausalLM.from_pretrained(p.MODEL,dtype=torch.bfloat16,**cfg).cuda().eval()
  gen=importlib.import_module(type(model).__module__.rsplit('.',1)[0]+'.generation_utils')
  assert Path(gen.__file__).read_bytes()==(O/'generation_utils.py.txt').read_bytes()
  qm,params,ck=p.load_qumix()
  assert ck==pr['calibration'] and not getattr(model.config,'use_sliding_window',False)
  for j in sorted(jobs,key=lambda j:(j['n'],j['mode'])):
   fid=j['fid']
   for arm in 'AE':
    if (fid,arm) in done:continue
    guard()
    if arm=='E' and done[fid,'A']['original']==done[fid,'A']['natural']:
     alias(j,'E','A',done)
    else:
     tm=time.monotonic();d=temp();r=start(j,arm)
     print(time.ctime(),'Start',j['uid'],j['mode'],fid,arm,d.name)
     with gzip.open(d/'trace.jsonl.gz','wb',compresslevel=2) as g:
      r['trace']=g
      res=scope['replay'](model,tok,gen,dict(mode=j['mode'],query_offsets=[]),policy['policy'],qm,params,prompts[j['key']],branch=r)
     finish(d,j,arm,r,res,'generated',tm)
     done[fid,arm]=audited(j,arm)
    report(jobs,done)
 assert len(done)==148
 checkall(jobs,done)
 report(jobs,done)
 finalize()
if __name__=='__main__':execute(sys.argv[2])
PY123
cat > "$w/queue.sh" <<'SH123'
set -euo pipefail
py=$1
o=$2
locks=$3
trap 'echo "$(date -Is) H123-A queue exit $?"' EXIT
"$py" -B -P -u "$o/worker.py" "$o" prepare
[[ ! -s "$o/FINISHED" ]] || exit 0
declare -A cooldown=()
oom=0
while :; do
 (( $(df -B1 --output=avail "$o" | tail -1) >= 21474836480 )) || exit 75
 while read -r i uuid mem mode name; do
  [[ "$i" =~ ^[3-6]$ && "$name" == *H200* && "$mode" == Default && "$uuid" == GPU-* && "$mem" =~ ^[0-9]+$ ]] || continue
  (( mem>=40960 && SECONDS>=${cooldown[$i]:-0} )) || continue
  exec 8>>"$locks/$uuid.lock"
  if flock -n 8; then
   log=$(mktemp "$o/gpu${i}_XXXXXX.log")
   echo "$(date -Is) H123-A GPU=$i UUID=$uuid free=$mem MiB | $log"
   rc=0
   CUDA_VISIBLE_DEVICES="$uuid" "$py" -B -P -u "$o/worker.py" "$o" run >"$log" 2>&1 || rc=$?
   tail -n 16 "$log"
   exec 8>&-
   if (( rc==0 )); then test -s "$o/FINISHED"; exit 0; fi
   if (( rc==75 )); then exit 75; fi
   if grep -Eiq 'CUDA out of memory|cudaErrorMemoryAllocation|OutOfMemoryError' "$log"; then
    oom=$((oom+1))
    (( oom<=6 )) || { echo "OOM retry limit reached; resume with same command";exit "$rc"; }
    cooldown[$i]=$((SECONDS+300))
    echo "OOM $oom; retry pending jobs only, GPU $i cooldown 300 s"
    continue
   fi
   exit "$rc"
  fi
  exec 8>&-
 done < <(timeout 30 nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode,name --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
 echo "$(date -Is) Waiting for Default H200 GPU 3-6 >=40 GiB"
 sleep 45
done
SH123
(
 cd "$w"
 sha256sum -c - <<'CHECK123'
bf342c543bda097c754d2e1aa230715435712cb9aa9c8ab876dcd7e511c00d84  worker.py
a2e962b5a919a4b6d93a7463ded976f0653d1c67d502a11e2394bbe64b2b47b9  queue.sh
CHECK123
)
"$py" -I -B -c 'import sys;compile(open(sys.argv[1]).read(),sys.argv[1],"exec")' "$w/worker.py"
bash -n "$w/queue.sh"
for f in worker.py queue.sh; do
 if [[ -e "$o/$f" ]]; then cmp "$w/$f" "$o/$f"; else cp -n "$w/$f" "$o/$f"; fi
done
log="$w/queue.log"
nohup bash "$o/queue.sh" "$py" "$o" "$locks" </dev/null >"$log" 2>&1 9>&9 &
pid=$!
echo "H123-A PID=$pid | Q + K | 16 A + 0-3 E | cap 24576"
echo "H200 3-6 Default, one GPU, >=40 GiB | disk reserve 20 GiB"
echo "Monitor: tail -f $log"
echo "Summary: $o/summary.txt | GPU logs: $o/gpu*.log"
echo "Results: $o/per_id.csv $o/pairs.csv $o/results"
echo "Archive: $o/h123a.zip | Checksum: $o/FINISHED"
sleep 8
tail -n 12 "$log"
if ! kill -0 "$pid" 2>/dev/null; then wait "$pid"; fi
)

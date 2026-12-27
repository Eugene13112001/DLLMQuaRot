import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
L=Path('h37_cpu_20261222_095845_LgoFHk/all.csv')
M=['qumix_k4v4','dllm_kvq_k4v4']
seed=20261222;B=50000;P=100000
rng=np.random.default_rng(seed)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
 if not rows:return
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def norm(c):
 n=c['n'];s=c['swaps'];net=c['fixed']-c['spoiled']
 return dict(**{k:c[k] for k in 'n swaps fixed spoiled other miss stay ties q_match h_match'.split()},net=net,
    gain_pp=100*net/n if n else None,net_per_swap=100*net/s if s else None,
    restore_pct=100*c['fixed']/s if s else None,q_pct=100*c['q_match']/n if n else None,h_pct=100*c['h_match']/n if n else None)
import re,functools
from tokenizers import Tokenizer
def tokenizer(cfg):
 from huggingface_hub import hf_hub_download
 paths=[Path(cfg['model'])/'tokenizer.json',Path('../aime90_loop_audit_98d1hpob/tokenizer.json'),Path.home()/'.cache/huggingface/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['revision']/'tokenizer.json']
 try:paths.append(Path(hf_hub_download(cfg['model'],'tokenizer.json',revision=cfg['revision'],local_files_only=True)))
 except Exception:pass
 for f in paths:
  if f.is_file() and sha(f.read_bytes())=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866':
   print('Tokenizer SHA256',sha(f.read_bytes()));return Tokenizer.from_file(str(f))
 raise RuntimeError('No matching offline DreamReasoner tokenizer')
@functools.lru_cache(None)
def word(i):return tok.decode([i],skip_special_tokens=False)
def kind(s):
 t=s.strip()
 if not t:return 'whitespace'
 if any(ch.isdecimal() for ch in t):return 'digit'
 if re.search(r'[=+*/^<>%×÷±√∑≤≥≠−-]|\\(?:frac|sqrt|cdot|times|sum|prod|pi|binom|leq|geq)',t):return 'operator'
 if any(c.isalpha() for c in t):return 'text'
 return 'other'
swaps=[];tasks=[]
def extract(meta,local,commits,t,gate):
 prev=0;run=0
 for n,x in enumerate(local,1):
  a,=x['q'];b,=x['chosen'];h=x['hidden'];i=x['n'];base=x['block']
  ia=h.index(a);ib=h.index(b);u=x['tokens'][ia];v=x['tokens'][ib]
  assert commits[base+b]==(i,v)
  later,final=commits.get(base+a,(None,None))
  if later is not None:assert later>i
  run=run+1 if prev and i==prev+1 else 1
  ka,kb=kind(word(u)),kind(word(v))
  dist=abs(a-b)
  e=dict(meta,ordinal=n,pass_id=i,block=base,step=x['step'],hidden=len(h),first=int(n==1),
   phase='before4096' if base<4096 else 'after4096',distance=dist,direction=b-a,far=int(dist>=17),
   dist_bin='1' if dist==1 else '2-4' if dist<=4 else '5-8' if dist<=8 else '9-16' if dist<=16 else '17+',
   gap_passes=i-prev if prev else None,streak=run,consecutive=int(run>1),category=x['category'],
   net=int(x['h_agrees'])-int(x['q_agrees']),tie=int(x['tie']),same=int(x['same_candidates']),
   top=x['q_top'],gap=x['q_gap'],margin=x['margin'],bf_margin=x['bf_margin'],bf_gain=x['bf_gain'],
   old=base+a,new=base+b,bf=base+x['bf_top'],old_id=u,new_id=v,old_token=repr(word(u)),new_token=repr(word(v)),
   old_kind=ka,new_kind=kb,math_proxy=int(bool({ka,kb}&{'digit','operator'})),
   whitespace=int('whitespace' in (ka,kb)),old_committed_pass=later,delay=later-i if later else None,
   old_final_id=final,old_final=repr(word(final)) if later else None,changed=int(final!=u) if later else None,
   old_in_output=int(base+a<len(t)),new_in_output=int(base+b<len(t)),
   context=repr(tok.decode(t[max(0,base-12):base+44],skip_special_tokens=False)))
  swaps.append(e);prev=i
 r=swaps[-len(local):] if local else []
 assert len(r)==gate['swaps']
 rate=lambda k:100*sum(z[k] for z in r)/len(r) if r else None
 tasks.append(dict(meta,checks=gate['n'],swaps=len(r),fixed=gate['fixed'],spoiled=gate['spoiled'],other=gate['other'],
   net=gate['fixed']-gate['spoiled'],net_per100=rate('net'),net_per100_checks=100*(gate['fixed']-gate['spoiled'])/gate['n'] if gate['n'] else None,
   swaps_per1k=1000*len(r)/meta['length'],first_net=r[0]['net'] if r else None,first_block=r[0]['block'] if r else None,
   max_streak=max((e['streak'] for e in r),default=0),consecutive_pct=rate('consecutive'),math_pct=rate('math_proxy'),
   mean_distance=np.mean([e['distance'] for e in r]) if r else None,far_pct=rate('far'),late=sum(e['phase']=='after4096' for e in r)))

def audit():
 global tok

 zpath=D/'h35.zip';digest=sha(zpath.read_bytes())
 assert digest=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 assert json.loads((D/'FINISHED').read_bytes())==dict(checked=226,sha256=digest)
 lb=L.read_bytes();(O/'length_source.csv').write_bytes(lb)
 assert sha(lb)=='6ca97c174a119813c85909319c51ccd9968c11702d1034eb4bc0b1183bc0f253'
 lengths={(r['ds'],int(r['id'])):int(r['length']) for r in csv.DictReader(io.StringIO(lb.decode('utf-8-sig'))) if r['mode']=='bf16'}
 print('H35 SHA256',digest,'BF lengths SHA256',sha(lb),'seed',seed,'bootstrap',B,'permutations',P,sys.version,np.__version__,platform.platform())
 data=[];passes=0;events=[]
 with zipfile.ZipFile(zpath) as z:
  sums=json.loads(z.read('manifest.json'))
  def get(n):
   b=z.read(n);assert sha(b)==sums[n],n
   return b
  for n in ('plan.json','protocol.json','per_id.csv','summary.txt','per_id_bands.csv','manifest.json'):
   (O/('source_'+n)).write_bytes(get(n) if n!='manifest.json' else z.read(n))
  tok=tokenizer(json.loads(get("protocol.json")))
  sig=sha(get('protocol.json'));jobs=json.loads(get('plan.json'))
  assert len(jobs)==len({j['key'] for j in jobs})==226
  for ix,j in enumerate(jobs,1):
   k=j['key'];d=json.loads(get(k+'.json'));blob=get(k+'.jsonl.gz')
   assert d['job']==j and d['protocol']==sig and d['trace_sha']==sha(blob)
   assert sha(get('source/'+k+'.jsonl.gz'))==j['source_trace'] and sha(get('source/'+k+'.json'))==j['source_sha']
   meta={x:j[x] for x in ('key','id','ds','mode','outcome','control','h17','grade','length','terminal','passes')}
   meta['bf_length']=lengths[j['ds'],j['id']];meta['long']=int(meta['bf_length']>=4096)
   c=defaultdict(Counter);local=[];commits={}
   t=json.loads(get('source/'+k+'.json'))['token_ids']

   for i,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line);assert x['n']==i
    for pos in x['chosen']:
     ip=x['block']+pos
     assert ip not in commits and ip>=0
     commits[ip]=(i,x['tokens'][x['hidden'].index(pos)])
    if not x['gate']:
     assert x['chosen']==x['q'];continue
    h=x['hidden'];p=x['bf_probs'];a,=x['q'];b,=x['chosen']
    order=sorted(range(len(h)),key=lambda l:(-p[l],h[l]!=a,h[l]))
    v=h[order[0]];tie=p[order[0]]==p[order[1]]
    same=all(x['tokens'][h.index(t)]==x['bf_tokens'][h.index(t)] for t in (a,b,v))
    cat=('stay' if a==v else 'miss') if a==b else ('fixed' if b==v else 'spoiled' if a==v else 'other')
    assert (cat,v,tie,same)==(x['category'],x['bf_top'],x['tie'],x['same_candidates'])
    if a!=b:local.append(x)
    before=x['block']<4096
    bands=['gate','early' if before else 'late','same' if same else 'different','tie' if tie else 'strict']
    if not tie and same:bands.append('strict_same')
    if not x['count_changed']:bands.append('same_count')
    if not j['terminal']:bands.append('no_loop')
    for band in bands:
     c[band].update(dict(n=1,swaps=int(a!=b),q_match=int(a==v),h_match=int(b==v),ties=int(tie)))
     c[band][cat]+=1
    events.append(dict(key=k,pass_id=i,block=x['block'],step=x['step'],q=a,h17=b,bf=v,category=cat,same=same,tie=tie,
         q_top=x['q_top'],gap=x['q_gap'],margin=x['margin'],bf_margin=x['bf_margin'],count_changed=x['count_changed']))
   assert len(t)==j['length'] and all(commits[l][1]==v for l,v in enumerate(t))
   extract(meta,local,commits,t,c['gate'])
   for ev in local:raw.write(json.dumps(dict(key=k,event=ev))+'\n')
   passes+=i
   assert i==j['passes']==d['passes'] and c['gate']['n']==j['checks'] and c['gate']['swaps']==j['swaps'],k
   for name in ('n','swaps','fixed','spoiled','other','miss','stay','ties','q_match','h_match'):
    assert c['gate'][name]==d['stats'].get('gate',{}).get(name,0),(k,name)
   data.append((meta,c))
   if ix%20==0:print('Verified',ix,'/226')
 for m,expected in zip(M,[(15417,3981,2216,1330),(15721,3027,1758,1098)]):
  a=[(t,c) for t,c in data if t['mode']==m]
  assert Counter(t['ds'] for t,c in a)==dict(aime=83,omni=30)
  assert tuple(sum(c['gate'][f] for t,c in a) for f in ('n','swaps','fixed','spoiled'))==expected
 assert len({(t['ds'],t['id']) for t,c in data})==113
 print('Verified 226/226 | passes',passes,'gate',len(events))
 assert passes==756531 and len(events)==31138 and len(swaps)==7008
 save('checks',events)
 return data
def exact(w,l):
 n=w+l
 return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
def holm(rows):
 for family in set(x['family'] for x in rows):
  group=sorted([x for x in rows if x['family']==family],key=lambda x:x['p'])
  last=0
  for i,r in enumerate(group):
   last=max(last,min(1.,r['p']*(len(group)-i)));r['holm']=last
def boot(a):
 return np.concatenate([a[rng.integers(len(a),size=(min(1000,B-i),len(a)))].mean(axis=1) for i in range(0,B,1000)])
def stats():
 tests=[];summ=[];pairs=[];outcomes=[];notes=[]
 def summary(m,ds,out,name,value,r):
  if not r:return
  c=Counter(x['category'] for x in r)
  vals=[x['changed'] for x in r if x['changed']!=None and x['old_in_output']]
  summ.append(dict(mode=m,ds=ds,outcome=out,feature=name,value=value,events=len(r),tasks=len(set(x['key'] for x in r)),
   fixed=c['fixed'],spoiled=c['spoiled'],other=c['other'],net_pct=100*(c['fixed']-c['spoiled'])/len(r),
   old_observed=len(vals),old_changed=sum(vals),old_changed_pct=100*np.mean(vals) if vals else None))
 def paired(m,feature,rows):
  a=[]
  for key,events in rows.items():
   pos=[x['net'] for x in events if x[feature]]
   neg=[x['net'] for x in events if not x[feature]]
   if not pos or not neg:continue
   v=100*(np.mean(pos)-np.mean(neg));a.append(v)
   pairs.append(dict(key=key,feature=feature,yes=len(pos),no=len(neg),delta_pp=v))
  if not a:
   notes.append([m,feature,'no pairs']);return
  a=np.array(a);ci=np.percentile(boot(a),[2.5,97.5]);count=0
  for i in range(0,P,1000):
   s=(2*rng.integers(2,size=(min(1000,P-i),len(a)))-1)@a
   count+=int((np.abs(s)>=abs(a.sum())-1e-9).sum())
  tests.append(dict(family='within_task',mode=m,label=feature+'_yes_minus_no',metric='net_per100',n=len(a),
    delta=a.mean(),lo=ci[0],hi=ci[1],p=(1+count)/(P+1),method='sign flip',sign_p=exact(int((a>0).sum()),int((a<0).sum()))))
 def contrast(m,label,k,groups):
  obs=0;null=np.zeros(P);samples=np.zeros(B);weight=0;desc=[]
  for ds,(aa,bb) in groups.items():
   a=np.array(aa);b=np.array(bb);desc.append(f'{ds}={len(a)}/{len(b)}')
   if not len(a) or not len(b):continue
   n=len(a);v=np.r_[a,b];wt=n*len(b)/len(v);weight+=wt
   obs+=wt*(a.mean()-b.mean());samples+=wt*(boot(a)-boot(b))
   for i in range(0,P,1000):
    order=rng.random((min(1000,P-i),len(v))).argsort(axis=1)
    null[i:i+1000]+=wt*(v[order[:,:n]].mean(axis=1)-v[order[:,n:]].mean(axis=1))
  if not weight:
   notes.append([m,label,k,'empty strata']);return
  lo,hi=np.percentile(samples/weight,[2.5,97.5])
  tests.append(dict(family='outcomes',mode=m,label=label,metric=k,n=' '.join(desc),delta=obs/weight,
    lo=lo,hi=hi,p=(1+int((abs(null)>=abs(obs)-1e-9).sum()))/(1+P),method='permutation within dataset'))
 for m in M:
  a=[x for x in tasks if x['mode']==m];r=[x for x in swaps if x['mode']==m]
  print(m,len(a),'tasks',len(r),'swaps',Counter(x['category'] for x in r),'unobserved deferred',sum(not x['old_in_output'] for x in r))
  groups=defaultdict(list)
  for x in r:groups[x['key']].append(x)
  for ds in ('all','aime','omni'):
   for out in ('all','recovered','lost','both_right','both_wrong'):
    sub=[x for x in r if ds in ('all',x['ds']) and out in ('all',x['outcome'])]
    ts=[x for x in a if ds in ('all',x['ds']) and out in ('all',x['outcome'])]
    if not ts:continue
    met={}
    for f in ('swaps','swaps_per1k','fixed','spoiled','net','net_per100','net_per100_checks','first_net','first_block','math_pct','mean_distance','max_streak','consecutive_pct'):
     y=[x[f] for x in ts if x[f]!=None]
     if y:met['mean_'+f]=float(np.mean(y));met['median_'+f]=float(np.median(y))
    outcomes.append(dict(mode=m,ds=ds,outcome=out,n=len(ts),no_swaps=sum(x['swaps']==0 for x in ts),**met))
    summary(m,ds,out,'all','all',sub)
    for f in ('phase','first','old_kind','new_kind','math_proxy','whitespace','dist_bin','consecutive','same','tie','category','long','ordinal_bin','margin_bin'):
     bins=defaultdict(list)
     for x in sub:bins[x[f]].append(x)
     for val,subset in bins.items():summary(m,ds,out,f,val,subset)
  for f in ('first','math_proxy','far','consecutive','whitespace','late'):paired(m,f,groups)
  for u,v in [('recovered','both_wrong'),('lost','both_right'),('recovered','lost')]:
   for k in ('fixed','net','net_per100','swaps_per1k','max_streak','first_net','math_pct','mean_distance'):
    contrast(m,u+'-'+v,k,{ds:[[x[k] for x in a if x['ds']==ds and x['outcome']==g and x[k]!=None] for g in (u,v)] for ds in ('aime','omni')})
 holm(tests)
 save('tests',tests);save('task_pairs',pairs);save('groups',summ);save('outcomes',outcomes)
 for x in outcomes:
  if x['ds']=='all':
   print(x['mode'],x['outcome'],'n',x['n'],'avg swaps %.2f fixed %.2f net %.2f'%(x['mean_swaps'],x['mean_fixed'],x['mean_net']))
 for x in tests:
  if x['family']=='within_task' or x['metric'] in ('fixed','net','max_streak') or x['holm']<.05:
   print('{mode} {label} {metric} n={n} delta={delta:+.3f} CI95=[{lo:+.3f},{hi:+.3f}] p={p:.5g} Holm={holm:.5g}'.format(**x))
 print('Significant after Holm:',sum(x['holm']<.05 for x in tests),'/',len(tests),'omitted:',notes)
 print('Exploratory only. Events within a trace are dependent. Changes at a deferred position do not identify counterfactual answers.')
if __name__=='__main__':
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 with gzip.open(O/'raw_swaps.jsonl.gz','wt',encoding='utf-8') as raw:audit()
 for x in swaps:
  x['ordinal_bin']=str(x['ordinal']) if x['ordinal']<=4 else '5-10' if x['ordinal']<=10 else '11+'
  x['margin_bin']='below015' if x['margin']<.015 else 'ge015'
  x['late']=int(x['block']>=4096)
 save('swaps',swaps);save('tasks',tasks);save('first_swaps',[x for x in swaps if x['first']])
 (O/'README.txt').write_text("""H38 exploratory. No fresh generation. Source H35 is retained separately on ext1. Each raw event includes native, local and BF16 candidates. Keys include dataset, ID and quantizer.
fixed/spoiled/other: agreement gained/lost/neither with BF16 at fixed count on H17 states, net = fixed - spoiled. Not task correctness. First is first actual swap. old/new = deferred/promoted zero-based generated offsets. Context is final H17 text, never a predictor. Tokens use Python repr to preserve spaces. changed refers to the deferred candidate at commitment, not to an alternate trajectory. Uncommitted and out-of-output excluded from old_changed_pct.
Distance is absolute within block. Far >=17. Streak = successive forward passes with a swap, resets on any intervening nonswap. Phase by block offset >=4096, long by native BF16 length >=4096. Math proxy is digit or operator in either candidate, not semantic classification.
Groups: pooled event descriptions. Outcomes: task means. Within-task tests: equal-task mean of difference in net agreement per 100 swaps, yes minus no, only tasks with both. Outcomes: mean feature difference between task groups, permutation within dataset weighted n1*n2/(n1+n2); counts in original units, pct and per100 in percentage points, first_net in -1/0/+1. Unavailable features excluded. Counts confounded by length. Labels based on saved grading; Omni includes automatic grades.
Two-sided, Holm per family across both quantizers; pointwise percentile bootstrap by task. Same tasks across quantizers never stacked. No independent validation or causal attribution. All effects exploratory.""")
 stats();print('COMPLETE')

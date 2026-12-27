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
def audit():
 zpath=D/'h35.zip';digest=sha(zpath.read_bytes())
 assert json.loads((D/'FINISHED').read_bytes())==dict(checked=226,sha256=digest)
 lb=L.read_bytes();(O/'length_source.csv').write_bytes(lb)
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
  sig=sha(get('protocol.json'));jobs=json.loads(get('plan.json'))
  assert len(jobs)==len({j['key'] for j in jobs})==226
  for ix,j in enumerate(jobs,1):
   k=j['key'];d=json.loads(get(k+'.json'));blob=get(k+'.jsonl.gz')
   assert d['job']==j and d['protocol']==sig and d['trace_sha']==sha(blob)
   assert sha(get('source/'+k+'.jsonl.gz'))==j['source_trace'] and sha(get('source/'+k+'.json'))==j['source_sha']
   meta={x:j[x] for x in ('key','id','ds','mode','outcome','control','h17','grade','length','terminal','passes')}
   meta['bf_length']=lengths[j['ds'],j['id']];meta['long']=int(meta['bf_length']>=4096)
   c=defaultdict(Counter)
   for i,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line);assert x['n']==i
    if not x['gate']:
     assert x['chosen']==x['q'];continue
    h=x['hidden'];p=x['bf_probs'];a,=x['q'];b,=x['chosen']
    order=sorted(range(len(h)),key=lambda l:(-p[l],h[l]!=a,h[l]))
    v=h[order[0]];tie=p[order[0]]==p[order[1]]
    same=all(x['tokens'][h.index(t)]==x['bf_tokens'][h.index(t)] for t in (a,b,v))
    cat=('stay' if a==v else 'miss') if a==b else ('fixed' if b==v else 'spoiled' if a==v else 'other')
    assert (cat,v,tie,same)==(x['category'],x['bf_top'],x['tie'],x['same_candidates'])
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
 save('events',events)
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
def analyze(data):
 tests=[];summ=[];items=[];bands='gate strict same strict_same same_count no_loop early late tie different'.split()
 for t,c in data:
  for b in bands:items.append(dict(t,band=b,**norm(c[b])))
 save('per_task_bands',items)
 save('per_task',[x for x in items if x['band']=='gate'])
 def test(fam,m,ds,label,v,answer=False):
  a=np.asarray(v,float)
  if not len(a):return
  w=int((a>0).sum());l=int((a<0).sum());z=a[a!=0]
  ci=np.percentile(boot(a),[2.5,97.5])
  count=0
  if len(z) and not answer:
   for i in range(0,P,2000):
    s=(2*rng.integers(2,size=(min(2000,P-i),len(z)))-1)@z
    count+=int((np.abs(s)>=abs(z.sum())-1e-10).sum())
  p=exact(w,l) if answer else (1+count)/(P+1) if len(z) else 1.
  tests.append(dict(family=fam,mode=m,ds=ds,label=label,n=len(a),win=w,loss=l,tied=len(a)-w-l,
    delta_pp=a.mean(),lo=ci[0],hi=ci[1],p=p,sign_p=exact(w,l),method='exact McNemar' if answer else 'paired sign flip'))
 def contrast(m,label,groups):
  # Within-benchmark contrasts. Preserve stratum and group sizes.
  obs=0;null=np.zeros(P);samples=np.zeros(B);weight=0;desc=[]
  for ds,(aa,bb) in groups.items():
   a=np.array(aa);b=np.array(bb);desc.append(f'{ds}={len(a)}/{len(b)}')
   if not len(a) or not len(b):continue
   n=len(a);v=np.r_[a,b];wt=n*len(b)/len(v);weight+=wt
   obs+=wt*(a.mean()-b.mean());samples+=wt*(boot(a)-boot(b))
   for i in range(0,P,1000):
    order=rng.random((min(1000,P-i),len(v))).argsort(axis=1)
    null[i:i+1000]+=wt*(v[order[:,:n]].mean(axis=1)-v[order[:,n:]].mean(axis=1))
  if not weight:return
  lo,hi=np.percentile(samples/weight,[2.5,97.5])
  tests.append(dict(family='associations',mode=m,ds='stratified',label=label,n=' '.join(desc),delta_pp=obs/weight,
     lo=lo,hi=hi,p=(1+int((abs(null)>=abs(obs)-1e-10).sum()))/(1+P),method='permutation within dataset'))
 for m in M:
  a=[x for x in items if x['mode']==m]
  for ds in ('all','aime','omni'):
   sub=[x for x in a if ds in ('all',x['ds'])]
   for b in bands:
    band=[x for x in sub if x['band']==b]
    for group in ('all','long','short','recovered','lost','both_right','both_wrong'):
     r=[x for x in band if group in ('all',x['outcome'],'long' if x['long'] else 'short')]
     if not r:continue
     total=Counter({k:sum(x[k] for x in r) for k in 'n swaps fixed spoiled other miss stay ties q_match h_match'.split()})
     g=[x['gain_pp'] for x in r if x['n']]
     summ.append(dict(ds=ds,mode=m,band=b,group=group,tasks=len(r),eligible=len(g),mean_pp=np.mean(g) if g else None,
      control=sum(x['control'] for x in r),h17=sum(x['h17'] for x in r),**norm(total)))
     if group=='all' and b=='gate':
      test('primary' if ds=='all' else 'datasets',m,ds,'agreement',g)
      test('accuracy',m,ds,'accuracy',[100*(x['h17']-x['control']) for x in r],True)
     if ds=='all' and group=='all' and b in ['strict','same','strict_same','no_loop','same_count']:test('sensitivity',m,ds,b,g)
  gate=[x for x in a if x['band']=='gate' and x['n']]
  for label,f,u,v in [('BF_length_long_minus_short','long',1,0),('recovered_minus_lost','outcome','recovered','lost')]:
   contrast(m,label,{ds:[[x['gain_pp'] for x in gate if x['ds']==ds and x[f]==k] for k in (u,v)] for ds in ('aime','omni')})
  early={x['key']:x['gain_pp'] for x in a if x['band']=='early' and x['n']}
  late={x['key']:x['gain_pp'] for x in a if x['band']=='late' and x['n']}
  test('associations',m,'all','late_minus_early',[late[k]-early[k] for k in sorted(early.keys()&late.keys())])
 holm(tests);save('tests',tests);save('groups',summ)
 for x in tests:
  print('{family} {mode} {ds} {label} n={n} delta={delta_pp:+.3f} pp CI95=[{lo:+.3f},{hi:+.3f}] p={p:.6g} Holm={holm:.6g}'.format(**x))
 print('Primary: equal task weights, H17 minus Q agreement with BF16 rank at fixed Q count on H17 states, percentage points per eligible check. Zero-check tasks excluded from agreement only.')
 print('Two-sided tests; Holm within each family. Pointwise task bootstrap CIs. Exploratory, previously inspected data. No independent pass assumption.')
 print('Length: BF16 output >=4096 vs shorter. Phase: block start >=4096 minus earlier, only traces with both. Outcome: recovered vs lost. Stratified contrasts weighted by n1*n2/(n1+n2); no causal inference.')
 print('Same tokens: BF16 and Q at compared positions. Accuracy: saved grades, including automatic Omni grades. No live speed measurement.')
if __name__=='__main__':
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 analyze(audit())
 print('COMPLETE')

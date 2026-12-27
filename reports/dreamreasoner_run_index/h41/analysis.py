import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
R=Path('h39_offline_20261222_211407_LZTTym.zip')
M=['qumix_k4v4','dllm_kvq_k4v4']
seed=20261223;B=50000;P=100000
rng=np.random.default_rng(seed)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
 if not rows:return
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def audit():
 zpath=D/'h35.zip';
 with zpath.open('rb') as src:digest=hashlib.file_digest(src,'sha256').hexdigest()
 assert digest=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 assert json.loads((D/'FINISHED').read_bytes())==dict(checked=226,sha256=digest)
 print('H35 SHA256',digest,'seed',seed,'bootstrap',B,'sign flips',P,sys.version,np.__version__)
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
   c=defaultdict(Counter)
   for i,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line);assert x['n']==i
    qp=x['probs']
    assert bool(x['gate'])==(x['block']>=32 and len(x['q'])==1 and len(qp)>1 and max(qp)<=.60 and max(qp)-sorted(qp)[-2]<=.02)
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
    lp=x['local_probs'];l=x['local']
    assert len(lp)==len(qp)==len(p)==len(h) and all(math.isfinite(z) for z in lp+qp+p)
    winner=min(range(len(h)),key=lambda t:(-lp[t],h[t]!=a,h[t]))
    margin=max(lp)-sorted(lp)[-2];gap=max(qp)-sorted(qp)[-2]
    assert h[winner]==l and abs(margin-x['margin'])<1e-7 and abs(gap-x['q_gap'])<1e-7
    assert b==(l if x['margin']>=.01 else a)
    gain=int(l==v)-int(a==v)
    same_local=all(x['tokens'][h.index(t)]==x['bf_tokens'][h.index(t)] for t in {a,l,v})
    events.append(dict(**meta,pass_id=i,block=x['block'],step=x['step'],hidden=len(h),q=a,local=l,bf=v,chosen=b,
     proposed=int(l!=a),accepted=int(b!=a),gain=gain,h17_gain=int(b==v)-int(a==v),q_agrees=int(a==v),
     q_top=max(qp),gap=gap,margin=x['margin'],ratio=x['margin']/(gap+EPS),distance=abs(a-l),tie=int(tie),
     same_tokens=int(same_local),bf_margin=x['bf_margin'],count_changed=int(x['count_changed']),category=cat))
    events[-1].update(details(x,h,qp,p,a,l,v))
    raw.write(json.dumps(dict(key=k,event=x),separators=(',',':'))+'\n')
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
 assert passes==756531 and len(events)==31138
 return events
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
EPS=.001
def details(x,h,qp,p,a,l,v):
 assert len(set(h))==len(h)>=2
 alt=sorted((s for s in h if s!=a),key=lambda s:(-qp[h.index(s)],s))
 order=[a]+alt
 second=alt[0];top=qp[h.index(second)]
 tied=[s for s in alt if qp[h.index(s)]==top]
 rank=order.index(l)+1
 return dict(second=second,local_rank=rank,bf_q_rank=order.index(v)+1,
  q_not_max=int(qp[h.index(a)]!=max(qp)),q_top_tie=int(qp.count(max(qp))>1),
  alt_tie=int(len(tied)>1),local_among_best_alt=int(l in tied),
  second_match=int(second==v),local_match=int(l==v),
  second_random_tie_match=int(v in tied)/len(tied),random_match=int(a!=v)/len(alt),
  random_same_local=int(l!=a)/len(alt),only_one_alt=int(len(alt)==1),
  same_tokens_all=int(x['tokens']==x['bf_tokens']),
  q_token=x['tokens'][h.index(a)],second_token=x['tokens'][h.index(second)],
  local_q_token=x['tokens'][h.index(l)],bf_token=x['bf_tokens'][h.index(v)])
def crosscheck(events):
 with R.open('rb') as f:dig=hashlib.file_digest(f,'sha256').hexdigest()
 assert dig=='7b594764c6f50617f7c5991aec25941e740f2a19e85ecb6c61a25884556e7fe7'
 print('H39 SHA256',dig)
 with zipfile.ZipFile(R) as z:
  refs=csv.DictReader(io.StringIO(z.read('events.csv').decode('utf-8-sig')))
  with np.load(io.BytesIO(z.read('decisions.npz')),allow_pickle=False) as mask:
   old=mask['H17'];new=mask['ratio_1']
 assert len(old)==len(new)==len(events)
 for i,e in enumerate(events):
  r=next(refs)
  assert r['key']==e['key'] and all(int(r[k])==e[k] for k in ('pass_id','q','chosen','local','bf','proposed','accepted'))
  e['ratio1']=int(e['proposed'] and e['ratio']>=1)
  assert (e['accepted'],e['ratio1'])==(old[i],new[i])
  for pol,flag in [('H17','accepted'),('Ratio1','ratio1')]:
   on=e[flag]
   for method,field in [('local','local_match'),('second','second_match'),('random','random_match'),('tie_avg','second_random_tie_match')]:
    e[pol+'_'+method]=e[field] if on else e['q_agrees']
 assert next(refs,None) is None
 assert sum(e['proposed'] for e in events)==11128
 assert [sum(e['ratio1'] for e in events if e['mode']==m) for m in M]==[4113,3213]
 save('events',events)
def compare(events):
 arr=lambda k:np.array([e[k] for e in events])
 keys,one,idx=np.unique(arr('key'),return_index=True,return_inverse=True)
 idx=idx.reshape(-1);assert len(keys)==226
 mode=arr('mode')[one];ds=arr('ds')[one]
 q=arr('q_agrees');rank=arr('local_rank');bf=arr('bf');l=arr('local')
 strict=(arr('tie')+arr('q_top_tie')+arr('alt_tie')+arr('q_not_max')==0)
 bands={'all':np.ones(len(events),bool),'strict':strict,'strict_same_tokens':strict & (arr('same_tokens_all')==1),
 'before4096':arr('block')<4096,'from4096':arr('block')>=4096,'3plus_hidden':arr('hidden')>2,
 'unique_bf':arr('tie')==0,'same_count':arr('count_changed')==0,'nonterminal':arr('terminal')==0}
 summary=[];byid=[];ranks=[];tests=[];draws={};switch=[]
 def test(v,m,pol,other):
  title=m+'_'+pol+'_vs_'+other
  boots=boot(v);lo,hi=np.quantile(boots,[.025,.975])
  diff=v.mean();flips=[]
  for start in range(0,P,1000):
   signs=2*rng.integers(2,size=(min(1000,P-start),len(v)),dtype=np.int8)-1
   flips.append((signs*v).mean(axis=1))
  null=np.concatenate(flips);pv=(1+np.count_nonzero(abs(null)>=abs(diff)-1e-12))/(P+1)
  tests.append(dict(family='all8',mode=m,policy=pol,vs=other,tasks=len(v),delta_pp=diff,lo=lo,hi=hi,p=pv,
   wins=int(sum(v>1e-12)),losses=int(sum(v< -1e-12)),ties=int(sum(abs(v)<=1e-12))))
  draws[title+'_boot']=boots;draws[title+'_null']=null
 for pol,flag in [('H17','accepted'),('Ratio1','ratio1')]:
  active=arr(flag).astype(bool)
  choices={k:arr(pol+'_'+k) for k in ('local','second','random','tie_avg')}
  choices['Q']=q
  for band,mask in bands.items():
   count=lambda a:np.bincount(idx[mask],weights=a[mask],minlength=len(keys))
   n=count(np.ones(len(q)));sw=count(active)
   hits={k:count(x) for k,x in choices.items()}
   for i in np.flatnonzero(n):
    byid.append(dict(key=keys[i],mode=mode[i],ds=ds[i],id=events[one[i]]['id'],policy=pol,band=band,checks=int(n[i]),swaps=int(sw[i]),
     **{k+'_hits':v[i] for k,v in hits.items()}))
   for m in M:
    for dataset in ('all','aime','omni'):
     g=(mode==m)&(n>0)
     if dataset!='all':g&=ds==dataset
     if not g.any():continue
     selected=mask&g[idx]&active
     ns=int(sum(selected));base=dict(mode=m,ds=dataset,policy=pol,band=band,tasks=int(g.sum()),checks=int(n[g].sum()),swaps=ns)
     for method,x in choices.items():
      gain=(hits[method][g]-hits['Q'][g])/n[g]*100
      summary.append(dict(**base,method=method,task_pp=gain.mean(),task_match_pct=100*(hits[method][g]/n[g]).mean(),
       pooled_match_pct=100*hits[method][g].sum()/n[g].sum(),fixed=x[selected & (q==0)].sum(),
       spoiled=(1-x[selected & (q==1)]).sum(),hits_active=x[selected].sum()))
     if dataset=='all' and band=='all':
      assert g.sum()==113
      for other in ('second','random'):test(100*(hits['local'][g]-hits[other][g])/n[g],m,pol,other)
     if not ns:continue
     for label,cond in [('all',rank>=2),('2',rank==2),('3',rank==3),('4',rank==4),('5+',rank>=5),('3+',rank>=3),('strictly_below_best_alt',arr('local_among_best_alt')==0)]:
      w=selected&cond
      if not w.any():continue
      ranks.append(dict(**base,rank_group=label,n=int(w.sum()),pct=100*w.sum()/ns,
       local_hits=int(sum(l[w]==bf[w])),second_hits=int(sum(choices['second'][w])),random_hits=choices['random'][w].sum(),
       q_hits=int(q[w].sum()),local_wins=int((w&(l==bf)&(arr('second')!=bf)).sum()),
       second_wins=int((w&(l!=bf)&(arr('second')==bf)).sum())))
     if band in ('all','strict'):
      switch.append(dict(**base,same_second=int((selected&(rank==2)).sum()),among_best_alt=int(sum(arr('local_among_best_alt')[selected])),
       forced_only_one=int(sum(arr('only_one_alt')[selected])),expected_random_overlap=arr('random_same_local')[selected].sum()))
     if dataset=='all' and band in ('all','strict'):
      print(m,pol,band,'swaps',ns,'Q2',int(sum(rank[selected]==2)),'Q3+',int(sum(rank[selected]>=3)),
       'on swaps BF hits local/second/random',int(sum(l[selected]==bf[selected])),int(sum(choices['second'][selected])),round(choices['random'][selected].sum(),2))
 holm(tests)
 for x in tests:print(x['mode'],x['policy'],'local vs',x['vs'],'delta pp %.4f CI95 [%.4f, %.4f] p %.6g Holm %.6g'%(x['delta_pp'],x['lo'],x['hi'],x['p'],x['holm']))
 save('summary',summary);save('by_id',byid);save('rank_groups',ranks);save('overlap',switch);save('tests',tests)
 np.savez_compressed(O/'resamples.npz',**draws)
if __name__=='__main__':
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
 with gzip.open(O/'raw_checks.jsonl.gz','wt',encoding='utf8') as raw:events=audit()
 crosscheck(events);compare(events)
 (O/'README.txt').write_text("""H41 offline. Frozen H17 states, same checks and active decisions within each policy. H17: local != Q and margin>=.01. Ratio1: local != Q and margin/(gap+.001)>=1. Outside swaps all methods take Q. Q2 is the highest-scoring alternative to the original Q, ties by lower position. Q first by convention. strict excludes nonmaximal Q, tied Q leaders, tied best alternatives and tied BF16 leaders. BF tie rule follows H35 (Q then lower index). tie_avg averages over tied best alternatives. Random is the exact expectation under a uniform choice over all hidden positions except Q. No random seed for choice. Local denotes a position, the token still comes from K4/V4.
Hits, fixed and spoiled concern BF16 top-position agreement only. Task means weight tasks equally, pooled means weight checks equally. All checks including unchanged count in primary denominators. Rank groups overlap. before4096 uses block start. Source outcome and terminal refer to H17. Exploratory paired task-level sign flips and pointwise percentile bootstrap within each quantizer on 113 tasks, Holm over 8 comparisons. No generation, no predictions of final accuracy or speed. The controls still require the local trigger. Full original archives remain in place. Raw checks include every alternative and BF16 scores.""",encoding='utf8')
 print('COMPLETE H41 | frozen H17 positions only')

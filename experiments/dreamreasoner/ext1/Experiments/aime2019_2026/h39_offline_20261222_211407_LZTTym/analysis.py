import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
L=Path('h37_cpu_20261222_095845_LgoFHk/all.csv')
M=['qumix_k4v4','dllm_kvq_k4v4']
seed=20261223;B=50000;P=100000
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
 save('events',events)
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
CUTS=dict(margin=[.0025,.005,.0075,.01,.0125,.015,.0175,.02,.025,.03,.04,.05,.075,.10],
 gap=[1e-12,.0025,.005,.0075,.01,.0125,.015,.0175],ratio=[.25,.5,1,1.5,2,3,4,6,8,12,16,24,32],
 hidden=[5,9,13,17,21,25,29],q_top=[.2,.3,.4,.5,.55])
def analysis(events):
 tests=[];curve=[];table=[];per=[];transfer=[];contrasts=[];loo=[];diagnostics=[]
 val=lambda k:np.array([x[k] for x in events])
 keys,one,idx=np.unique(val('key'),return_index=True,return_inverse=True)
 idx=idx.reshape(-1)
 meta=[events[i] for i in one]
 ds,mode=val('ds')[one],val('mode')[one]
 ids=[(e['ds'],e['id']) for e in meta]
 assert len(keys)==226 and all(ids.count(t)==2 for t in ids)
 def counts(mask):return np.bincount(idx[mask],minlength=len(keys))
 prop=val('proposed')==1;gain=val('gain');margin=val('margin');ratio=val('ratio');gap=val('gap');hidden=val('hidden')
 allmask=np.ones(len(idx),bool);N=counts(allmask);A=counts(prop)
 assert np.all(N>0)
 qok=counts(val('q_agrees')==1)
 def scores(mask):
  sel=mask&prop
  n=counts(sel);f=counts(sel&(gain==1));s=counts(sel&(gain==-1))
  return n,f,s,100*(f-s)/N
 def test(family,m,d,label,v,unit):
  v=np.asarray(v,float);v=v[np.isfinite(v)]
  if not len(v):return
  w=int((v>0).sum());l=int((v<0).sum())
  ci=np.percentile(boot(v),[2.5,97.5])
  z=v[v!=0];p=1.
  if len(z):
   c=0
   for i in range(0,P,1000):
    sim=(2*rng.integers(2,size=(min(1000,P-i),len(z)))-1)@z
    c+=int((np.abs(sim)>=abs(z.sum())-1e-9).sum())
   p=(1+c)/(1+P)
  tests.append(dict(family=family,mode=m,ds=d,label=label,unit=unit,n=len(v),win=w,loss=l,ties=len(v)-w-l,
    delta=v.mean(),lo=ci[0],hi=ci[1],p=p,sign_p=exact(w,l)))
 subsets=[(m,d,(mode==m)&((ds==d) if d!='all' else True)) for m in M for d in ['all','aime','omni']]
 def aggregate(w,n,f,s,den):
  a=int(n[w].sum());b=int(f[w].sum());c=int(s[w].sum());tot=int(den[w].sum())
  return dict(tasks=int(w.sum()),active_tasks=int((n[w]>0).sum()),checks=tot,swaps=a,fixed=b,spoiled=c,other=a-b-c,net=b-c,
    per100_swaps=100*(b-c)/a if a else None,per100_checks=100*(b-c)/tot if tot else None)
 for feature,cuts in CUTS.items():
  values=val(feature)
  for lo,hi in zip([0]+cuts,cuts+[float('inf')]):
   mask=(values>=lo)&(values<hi);n,f,s,_=scores(mask);den=counts(mask)
   for m,d,w in subsets:
    curve.append(dict(mode=m,ds=d,feature=feature,lower=lo,upper=hi,h17_swaps=int(counts(mask&(val('accepted')==1))[w].sum()),**aggregate(w,n,f,s,den)))
 rules={'native':np.zeros(len(idx),bool),'all_proposals':allmask,'H17':margin>=.01,'margin015':margin>=.015}
 for k in [.0025,.005,.0075,.0125,.0175,.02,.025,.03,.04,.05,.075,.1]:rules[f'margin_{k}']=margin>=k
 for k in CUTS['ratio']:
  rules[f'ratio_{k}']=ratio>=k
  rules[f'H17_ratio_{k}']=(margin>=.01)&(ratio>=k)
 for k in [.005,.01,.015]:
  for coef in [-.5,.5,1]:
   rules[f'margin_{k}_gap_{coef}']=margin>=np.maximum(0,k+coef*gap)
  for h in [8,16,24]:
   rules[f'margin_{k}_hidden_le{h}']=(margin>=k)&(hidden<=h)
   rules[f'margin_{k}_hidden_gt{h}']=(margin>=k)&(hidden>h)
 assert np.array_equal(prop&rules['H17'],val('accepted').astype(bool))
 U={};S={};decisions={}
 for name,mask in rules.items():
  n,f,s,g=scores(mask);U[name]=g;S[name]=n;decisions[name]=(mask&prop).astype(np.int8)
  for m,d,w in subsets:
   table.append(dict(mode=m,ds=d,rule=name,mean_pp=g[w].mean(),q_match_pct=100*np.mean(qok[w]/N[w]),
     new_match_pct=100*np.mean((qok[w]+f[w]-s[w])/N[w]),**aggregate(w,n,f,s,N)))
  for i,key in enumerate(keys):
   per.append(dict(key=key,ds=ds[i],mode=mode[i],rule=name,checks=N[i],proposals=A[i],swaps=n[i],fixed=f[i],spoiled=s[i],net=f[i]-s[i],gain_pp=g[i]))
 np.savez_compressed(O/'decisions.npz',**decisions)
 for m,d,w in subsets:
  if d!='all':continue
  for feature,mask,scope in [('margin015_vs_010',margin>=.015,margin>=.01),('margin015_all',margin>=.015,allmask),
    ('gap_le010',gap<=.01,allmask),('ratio_ge2',ratio>=2,allmask),('hidden_le16',hidden<=16,allmask),
    ('margin015_no_tie',margin>=.015,(margin>=.01)&(val('tie')==0)),
    ('margin015_same_tokens',margin>=.015,(margin>=.01)&(val('same_tokens')==1))]:
   n1,f1,s1,_=scores(scope&mask);n0,f0,s0,_=scores(scope&~mask)
   good=w&(n1>0)&(n0>0)
   v=100*((f1[good]-s1[good])/n1[good]-(f0[good]-s0[good])/n0[good])
   for i,z in zip(np.flatnonzero(good),v):contrasts.append(dict(key=keys[i],label=feature,n_yes=n1[i],n_no=n0[i],delta=z))
   test('margin' if feature=='margin015_vs_010' else 'features',m,d,feature,v,'net_per100_proposals')
  for name in ['H17','margin015','all_proposals','ratio_2','H17_ratio_2']:
   if name not in U:continue
   test('fixed_rules',m,d,name+'-H17' if name!='H17' else 'H17-native',(U[name]-U['H17' if name!='H17' else 'native'])[w],'pp_per_check')
  for name in ('H17','margin015'):
   print(m,name,next(t for t in table if t['ds']==d and t['mode']==m and t['rule']==name))
 for tr,te in [('aime','omni'),('omni','aime')]:
  assert not ({ids[i] for i in np.flatnonzero(ds==tr)} & {ids[i] for i in np.flatnonzero(ds==te)})
  for trainmode in ['shared']+M:
   train=(ds==tr)&((mode==trainmode) if trainmode!='shared' else True)
   chosen=max(U,key=lambda k:(U[k][train].mean(),-S[k][train].mean()))
   for m in M:
    w=(ds==te)&(mode==m)
    diff=(U[chosen]-U['H17'])[w]
    transfer.append(dict(train=tr,test=te,train_mode=trainmode,test_mode=m,rule=chosen,train_pp=U[chosen][train].mean(),
      test_pp=U[chosen][w].mean(),baseline_pp=U['H17'][w].mean(),diff_pp=diff.mean(),swaps=int(S[chosen][w].sum()),tasks=int(w.sum())))
    if trainmode=='shared' or trainmode==m:
     test('transfer',m,te,trainmode+'_'+chosen+'-H17',diff,'pp_per_check')
    for i in np.flatnonzero(w):
     loo.append(dict(key=keys[i],train=tr,train_mode=trainmode,rule=chosen,test_gain=U[chosen][i],diff=U[chosen][i]-U['H17'][i]))
 holm(tests)
 for fn,rows in [('bins',curve),('policies',table),('per_task',per),('tests',tests),('paired_features',contrasts),('transfer',transfer),('transfer_per_task',loo)]:
  save(fn,rows)
 for r in tests:
  print('{family} {mode} {ds} {label} n={n} delta={delta:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] p={p:.6g} Holm={holm:.6g}'.format(**r))
 for t in transfer:
  if t['train_mode']=='shared':print('Shared transfer',t)
 print('Selected rules maximize equal-task gain per check, ties favor fewer swaps. All results on frozen H17 states only. No new answer or speed estimates.')
if __name__=='__main__':
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 with gzip.open(O/'raw_checks.jsonl.gz','wt',encoding='utf-8') as raw:events=audit()
 print('Events',len(events),'proposals',sum(x['proposed'] for x in events),'H17 swaps',sum(x['accepted'] for x in events))
 analysis(events)
 (O/'README.txt').write_text("""H39 offline, exploratory on previously examined data. Source archive retained separately, event order matches decisions.npz. One row per eligible check, including no change. BF16 is the reference ranking for one position on H17 states. Ties prefer original Q then lower position. Proposal = local leader differs from Q. Gain is +1 if the proposed change restores the BF16 leader, -1 if it breaks agreement, else 0. No intervention = 0. Fixed, spoiled refer only to rank agreement.
Margin is local top minus runner-up; gap is original Q top minus runner-up; ratio=margin/(gap+0.001), including exact zeros. Bins [lower,upper). All policies require a proposal. margin_k_gap_c means margin>=max(0,k+c*gap). H17_ratio requires margin>=.01. No rules use labels as features. Hidden count includes all remaining masked positions.
Features compare mean within-task differences per 100 proposals among tasks with both groups. margin015_vs_010 compares >=.015 to [.01,.015). Fixed and transfer contrasts measure mean task gain per 100 eligible checks, retaining zero-swap tasks. Equal task weights. Two-sided sign flips, pointwise percentile task bootstrap, Holm within each family. No pooling of correlated quantizers for inference. Shared training weights both quantizers equally. Transfer split by dataset, entire tasks held out. No independent confirmation given prior inspection. No trajectory changes simulated. Diagnostics do not estimate task accuracy. Original BF16 lengths from H37-Offline.""")
 print('COMPLETE')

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

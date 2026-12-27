import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
L=Path('h37_cpu_20261222_095845_LgoFHk/all.csv')
M=['qumix_k4v4','dllm_kvq_k4v4']
seed=56001;B=20000;P=50000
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
   jobs_map[k]=meta;last=-100;cum=Counter()
   c=defaultdict(Counter)
   for i,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line);assert x['n']==i
    assert last<=x['block']<24576;last=x['block']
    collect(x,j,cum)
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

assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from bisect import bisect_right
edges=[0,512,2048,4096,8192,16384,24576]
labels=[f'{a}-{b}' for a,b in zip(edges,edges[1:])]
jobs_map={};cells=defaultdict(Counter)
def collect(x,j,cum):
 b=x['block'];idx=bisect_right(edges,max(0,b))-1
 key=j['key'];c=cells[key,idx]
 q=x['q'];ch=x['chosen'];h=x['hidden'];bf=x['bf_native'];rank=x['bf_rank']
 assert len(q)==len(rank)==len(ch)>0 and set(q+ch+bf+rank)<=set(h)
 bad=int(sorted(q)!=sorted(rank));after=int(sorted(ch)!=sorted(rank))
 assert bad==1-int(x['q_agrees']) and after==1-int(x['h_agrees'])
 c['passes']+=1;c['native_set_diff']+=int(sorted(q)!=sorted(bf));c['count_diff']+=int(len(q)!=len(bf))
 if len(q)<len(h):
    c['choice']+=1;c['rankbad']+=bad;c['rankafter']+=after
    c['nt_choice']+=int(not x['tie']);c['nt_bad']+=int(not x['tie'] and bad)
    if len(q)==1:c['single']+=1;c['singlebad']+=bad
 if not x['gate']:return
 cat=x['category'];s=int(q!=ch);a=int(cat=='fixed');d=int(cat=='spoiled')
 assert bad-after==a-d
 gap=x['q_gap'];margin=x['margin'];bg=x['bf_margin']
 strict=int(not x['tie'] and gap>0 and not x['count_changed'] and x['tokens']==x['bf_tokens'])
 c.update(dict(checks=1,bad=bad,after=after,swaps=s,fixed=a,spoiled=d,other=int(cat=='other'),miss=int(cat=='miss'),ties=int(x['tie']),qgap=gap,bfgap=bg,margin=margin,strict=strict,strictbad=bad*strict,strictnet=(a-d)*strict))
 cum.update(dict(checks=1,bad=bad,after=after,fixed=a,spoiled=d,swaps=s))
 timeline.write(f"{key},{x['n']},{b},{idx},{cat},{cum['checks']},{cum['bad']},{cum['after']},{cum['fixed']},{cum['spoiled']},{cum['swaps']}\n")
def pct(a,b):return 100*a/b if b else None
def metrics(c):
 t={k:c[k] for k in 'passes choice rankbad rankafter nt_choice nt_bad single singlebad native_set_diff count_diff checks bad after swaps fixed spoiled other miss ties strict strictbad strictnet'.split()}
 n=c['checks'];net=c['fixed']-c['spoiled']
 assert c['rankbad']-c['rankafter']==net==c['bad']-c['after']
 assert c['bad']==c['fixed']+c['miss']+c['other']
 t.update(net=net,rank_pct=pct(c['rankbad'],c['choice']),rank_after_pct=pct(c['rankafter'],c['choice']),rank_nt_pct=pct(c['nt_bad'],c['nt_choice']),single_pct=pct(c['singlebad'],c['single']),count_pct=pct(c['count_diff'],c['passes']),set_pct=pct(c['native_set_diff'],c['passes']),check_pct=pct(n,c['passes']),bad_pct=pct(c['bad'],n),after_pct=pct(c['after'],n),net_pp=pct(net,n),net_choice_pp=pct(net,c['choice']),swaps_pct=pct(c['swaps'],n),repair_pct=pct(c['fixed'],c['bad']),harm_pct=pct(c['spoiled'],n-c['bad']),strict_bad_pct=pct(c['strictbad'],c['strict']),strict_net_pp=pct(c['strictnet'],c['strict']))
 for f in ('qgap','bfgap','margin'):t[f+'_pp']=pct(c[f],n)
 return t
def total(v):
 c=Counter()
 for a in v:c.update(a)
 return c
def fmt(x):return '-' if x is None else '%.3f'%x
def main():
 byid=[];acc=[];summary=[];tests=[];outcomes=[];paired=[];assoc=[]
 stages=list(enumerate(labels))+[(6,'early'),(7,'late'),(8,'whole')]
 ids={};vs={};traces={}
 for k,j in jobs_map.items():
    ids[k]=(j['ds'],j['id']);cs=[cells[k,i] for i in range(6)]
    for i,lab in stages:
        c=cs[i] if i<6 else total(cs[:3] if i==6 else cs[3:] if i==7 else cs)
        traces[k,i]=c;v=vs[k,i]=metrics(c)
        byid.append(dict(j,band=lab,**v))
        if i<6 and c['passes']:acc.append(dict(j,through=edges[i+1],**metrics(total(cs[:i+1]))))
 assert sum(vs[k,8]['checks'] for k in ids)==31138 and sum(vs[k,8]['swaps'] for k in ids)==7008
 save('per_trace',byid);save('cumulative',acc)
 def test(fam,subset,m,metric,label,values):
    a=np.asarray(values,float);n=len(a)
    if not n:return
    low,high=np.percentile(boot(a),[2.5,97.5])
    w=int(sum(a>1e-10));l=int(sum(a< -1e-10));p=1.
    z=a[abs(a)>1e-10]
    if len(z):
        c=0
        for start in range(0,P,1000):
            sim=(2*rng.integers(2,size=(min(1000,P-start),len(z)))-1)@z
            c+=int(sum(abs(sim)>=abs(z.sum())-1e-9))
        p=(1+c)/(P+1)
    tests.append(dict(family=fam,subset=subset,mode=m,metric=metric,contrast=label,n=n,mean=float(a.mean()),median=float(np.median(a)),lo=low,hi=high,up=w,down=l,tied=n-w-l,p=p,sign_p=exact(w,l)))
 fields=['rank_pct','bad_pct','net_pp','rank_after_pct','single_pct','rank_nt_pct','check_pct','net_choice_pp','after_pct','repair_pct','harm_pct','strict_bad_pct','strict_net_pp','qgap_pp','bfgap_pp','margin_pp','swaps_pct','count_pct','set_pct']

 deltas={}
 for sub in ('all','no_loop','aime','omni'):
    for m in M:
        keys=[k for k,j in jobs_map.items() if j['mode']==m and (sub=='all' or (sub=='no_loop' and not j['terminal']) or sub==j['ds'])]
        if sub in ('all','no_loop'):print('\n',m,sub,len(keys),'band | tasks | choice | rank% | checks | Q% | H17% | fixed spoiled | net pp')
        for i,lab in stages:
            active=[k for k in keys if vs[k,i]['passes']]
            v=metrics(total(traces[k,i] for k in active))
            a=dict(subset=sub,mode=m,band=lab,active=len(active),checked_ids=sum(vs[k,i]['checks']>0 for k in active),**v)
            for f in fields:
                vals=[vs[k,i][f] for k in active if vs[k,i][f]!=None]
                a['taskmean_'+f]=float(np.mean(vals)) if vals else None
            summary.append(a)
            if sub in ('all','no_loop'):print(lab,len(active),v['choice'],fmt(v['rank_pct']),v['checks'],fmt(v['bad_pct']),fmt(v['after_pct']),v['fixed'],v['spoiled'],fmt(v['net_pp']))
        for i,jj in [(6,7)]+[(i,i+1) for i in range(5)]:
            label=stages[jj][1]+' minus '+stages[i][1]
            for f in fields:
                d={ids[k]:vs[k,jj][f]-vs[k,i][f] for k in keys if vs[k,i][f]!=None and vs[k,jj][f]!=None}
                if i==6:
                    deltas[sub,m,f]=d
                    for k in keys:
                        if ids[k] in d:paired.append(dict(key=k,mode=m,subset=sub,metric=f,early=vs[k,6][f],late=vs[k,7][f],delta=d[ids[k]]))
                    if sub in ('all','no_loop'):
                        fam='primary' if sub=='all' and f in ('rank_pct','bad_pct','net_pp') else 'secondary_'+sub
                        test(fam,sub,m,f,label,list(d.values()))
                if d:adjacent.append(dict(mode=m,subset=sub,contrast=label,metric=f,n=len(d),mean=float(np.mean(list(d.values()))),median=float(np.median(list(d.values())))))
        for outcome in ('recovered','lost','both_right','both_wrong'):
            g=[k for k in keys if jobs_map[k]['outcome']==outcome]
            for i,lab in stages:
                active=[k for k in g if vs[k,i]['passes']]
                outcomes.append(dict(subset=sub,mode=m,outcome=outcome,band=lab,active=len(active),**metrics(total(traces[k,i] for k in active))))
    if sub in ('all','no_loop'):
        for f in fields:
            q,k=[deltas[sub,m,f] for m in M]
            test('interaction_'+sub,sub,'Q-K',f,'late minus early',[q[t]-k[t] for t in sorted(q.keys()&k.keys())])




 for m in M:
    for sub in ('all','no_loop'):
        for i in (6,7,8):
            for f in ('rank_pct','bad_pct','net_pp','net_choice_pp','after_pct'):
                cells2=defaultdict(list)
                for k,r in jobs_map.items():
                    if r['mode']!=m or (sub=='no_loop' and r['terminal']) or vs[k,i][f] is None:continue
                    cells2[r['ds'],r['control'],r['long']].append((vs[k,i][f],r['h17']-r['control']))
                for base in (0,1):
                    vals=[]
                    for (_,c,_),a in cells2.items():
                        if c==base and len(a)>1:
                            x=np.array(a,float);vals.extend(x-x.mean(0))
                    if not vals:continue
                    x,y=np.array(vals).T;den=x@x
                    if den<1e-10:continue
                    beta=x@y/den;se=np.sqrt(((x*(y-beta*x))**2).sum())/den
                    assoc.append(dict(mode=m,subset=sub,band=stages[i][1],control=base,metric=f,n=len(x),gain_pp_per_10pp=1000*beta,lo_hc0=1000*(beta-1.96*se),hi_hc0=1000*(beta+1.96*se)))
 holm(tests)
 save('bands',summary);save('tests',tests);save('paired_deltas',paired);save('adjacent',adjacent);save('by_outcome',outcomes);save('accuracy_association',assoc)
 print('\nWithin trajectory, late >=4096 minus early, pp. CIs pointwise.')
 for a in tests:
    if a['metric'] in ('rank_pct','bad_pct','net_pp'):
        print(a['subset'],a['mode'],a['metric'],'n',a['n'],'%+.3f CI [%+.3f,%+.3f] p %.5g Holm %.5g'%(a['mean'],a['lo'],a['hi'],a['p'],a['holm']))
 print('Retrospective only. No causal inference. No new generations.')
adjacent=[]
(O/'README.txt').write_text("""H56. Frozen H35 replay, AIME83 and Omni30 only. Intervals [start,end) by current block start relative to generated output, negatives in first bin. A straddling block stays in one bin. Early <4096, late >=4096. Cumulative includes observations up to the end of the last recorded block in a bin, not imputed after stopping.
BF ranking is recomputed on the recorded H17 state, including all earlier edits. Q is the uncorrected local choice there, not a separate native path. Choice: number selected < number hidden. rank_pct compares sets of equal cardinality against top-k BF (ties favor Q); rank_nt_pct removes BF boundary ties. single_pct is restricted to one choice with competition. set_pct compares actual BF and Q sets including count changes over all passes. count_pct measures number changes. H17 gate: start>=32, one selected, >=2 hidden, confidence<=.60, top gap<=.02. On gate checks bad_pct and after_pct measure BF rank disagreement before and after the edit. net_pp = 100*(fixed-spoiled)/checks. net_choice_pp uses all competitive passes. fixed and spoiled are ranking events, not final answers. Strict requires same candidates at every hidden position, unique Q and BF tops and same native count. repair_pct denominator is initial disagreements; harm_pct denominator is initial agreements. qgap_pp,bfgap_pp,margin_pp are mean gaps in probability points on gate checks. Missing denominators blank.
bands.csv pooled rates vs taskmean columns; paired tests use only trajectories with both denominators nonzero, equal weight per problem, not per check. Q-K uses common IDs. Intervals percentile task bootstrap; two-sided sign flip of task differences assumes symmetry; Holm primary 6 comparisons (2 modes x rank_pct,bad_pct,net_pp). Interactions and sensitivity separate exploratory families. Adjacent changes descriptive. No_loop drops entire terminal-repeat H17 trajectories. Surviving late trajectories are selected. CC lengths are not independent samples. Outcomes are H17 vs saved K4/V4 control. accuracy_association: retrospective OLS slope per +10 pp metric within dataset x BF length group, split by control correctness, nominal HC0 intervals. Same trajectory determines metrics and outcome; no causal or predictive claims. Original H35 archive remains in place. raw_checks contains every gated record. All checks on the frozen states, no candidate execution.""")
with gzip.open(O/'raw_checks.jsonl.gz','wt',encoding='utf8') as raw,gzip.open(O/'timeline.csv.gz','wt',encoding='ascii') as timeline:
 timeline.write('key,pass_id,block,band_index,category,cum_checks,cum_bad,cum_after,cum_fixed,cum_spoiled,cum_swaps\n')
 events=audit()
main()
print('COMPLETE H56')



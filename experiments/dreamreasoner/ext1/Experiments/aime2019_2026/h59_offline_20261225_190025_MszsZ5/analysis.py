import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=Path('dream_h35_bf_audit_24576_v1')
L=Path('h37_cpu_20261222_095845_LgoFHk/all.csv')
M=['qumix_k4v4','dllm_kvq_k4v4']
seed=59001;B=5000;P=0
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
 print('H35 SHA256',digest,'BF lengths SHA256',sha(lb),'seed',seed,'bootstrap',B,sys.version,np.__version__,platform.platform())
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
   hist=deque(maxlen=32)
   c=defaultdict(Counter)
   for i,line in enumerate(gzip.GzipFile(fileobj=io.BytesIO(blob)),1):
    x=json.loads(line);assert x['n']==i
    assert last<=x['block']<24576;last=x['block']

    qp=x['probs']
    assert bool(x['gate'])==(x['block']>=32 and len(x['q'])==1 and len(qp)>1 and max(qp)<=.60 and max(qp)-sorted(qp)[-2]<=.02)
    if not x['gate']:
     assert x['chosen']==x['q'];hist.append(x);continue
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
    features(x,hist,events[-1]);hist.append(x)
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
from collections import deque
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
EPS=.001;jobs_map={};X=[];C=[];positions=[];targets=[];offset=[0]
acols='is_q alt2 gap gap2 near tie rank pos distance side top_q hidden_q step_q block_q top_alt hidden_alt same_id'.split()
bcols='prev_seen prev_conf prev_change prev_same prev_lead prev_top speed_q speed_alt mean_top_q prior_gap_q'.split()
ccols='local_top local_gap local_gap2 local_shift local_tie local_rank margin_leader margin_q local_adv'.split()
def features(x,hist,e):
 h=x['hidden'];q=e['q'];a=h.index(q);p=x['probs'];l=x['local_probs'];t=x['tokens']
 assert len(h)==len(set(h))==len(t)
 order=sorted(range(len(h)),key=lambda i:(-p[i],h[i]!=q,h[i]))
 alt=next(i for i in order if i!=a);e['second']=h[alt]
 recent=hist[-1] if hist and hist[-1]['block']==x['block'] else None
 prev=dict(zip(recent['hidden'],zip(recent['probs'],recent['tokens']))) if recent else {}
 speed=sum(len(y['q']) for y in hist)/max(1,len(hist))
 avg=sum(max(y['probs']) for y in hist)/max(1,len(hist))
 pg=sum(max(y['probs'])-sorted(y['probs'])[-2] if len(y['probs'])>1 else 0 for y in hist)/max(1,len(hist))
 pq=prev.get(q,(0,None))[0];mx=max(p);ml=max(l);lp=l[a];r=[]
 for i,j in enumerate(h):
    u=int(i==a);v=int(i==alt);g=min(10,(mx-p[i])*100);d=min(10,(ml-l[i])*100)
    z,w=prev.get(j,(0,None));seen=int(j in prev)
    A=[u,v,g,g*g,int(g<=2),int(p[i]==mx),sum(y>p[i] for y in p),j,abs(j-q),int(j>q),u*mx,u*len(h),u*x['step'],u*math.log1p(x['block']),v*mx,v*len(h),int(t[i]==t[a])]
    B0=[seen,z,seen*(p[i]-z),int(t[i]==w),z-pq,int(seen and z==max(recent['probs'])),speed*u,speed*v,avg*u,pg*u]
    L0=[int(j==e['local']),d,d*d,l[i]-p[i],int(l[i]==ml),sum(y>l[i] for y in l),e['margin']*int(j==e['local']),e['margin']*u,l[i]-lp]
    X.append(A+B0+L0);positions.append(j);targets.append(int(j==e['bf']))
    if u or v:r.append((u,A+B0+L0))
 # Check classification uses only Q and its top alternative plus global check features.
 f,g=[z for _,z in sorted(r,reverse=True)]
 s=len(acols);b=s+len(bcols)
 C.append(f[:s]+g[:s]+f[s:b]+g[s:b]+f[b:]+g[b:]+[e['margin'],int(q!=e['local']),abs(q-e['local'])])
 offset.append(len(X))
with gzip.open(O/'raw_checks.jsonl.gz','wt') as raw:events=audit()
N=len(events);idx=np.arange(N)
X=np.asarray(X,float);C=np.asarray(C,float);off=np.asarray(offset);pos=np.asarray(positions)
Y=np.asarray(targets);owner=np.repeat(idx,np.diff(off))
assert np.isfinite(X).all() and np.isfinite(C).all() and np.all(np.add.reduceat(Y,off[:-1])==1)
def field(k):return np.array([e[k] for e in events])
q=field('q');bf=field('bf');h17=field('chosen');local=field('local');sec=field('second')
m=field('mode');ds=field('ds');strict=field('tie')==0
labels=['stay','miss','fixed','spoiled','other']
cat=field('category');T=np.column_stack([cat==k for k in labels]).astype(float);assert np.all(T.sum(1)==1)
tasks=sorted(set((j['ds'],j['id']) for j in jobs_map.values()))
folds={}
for d in ['aime','omni']:
 group=[k for k in tasks if k[0]==d]
 for n,i in enumerate(rng.permutation(len(group))):folds[group[i]]=n%5
tid=np.array([tasks.index((e['ds'],e['id'])) for e in events])
fold=np.array([folds[tasks[i]] for i in tid])
save('folds',[dict(task_id=i,ds=d,id=j,fold=folds[d,j]) for i,(d,j) in enumerate(tasks)])
np.savez_compressed(O/'features.npz',candidate=X,checks=C,offset=off,positions=pos,bf_target=Y,classes=T,task=tid,fold=fold)
cuts={'A':len(acols),'B':len(acols+bcols),'C':X.shape[1]}
spec=dict(seed=seed,candidate_columns=acols+bcols+ccols,check_columns=[part+'_'+n for cols in (acols,bcols,ccols) for part in ('q','alt') for n in cols]+['margin','proposes','distance'],classes=labels,cut=cuts,
model='Separate ridge least squares ranker and five one-vs-rest scores. Training-only scaling, lambda=0.01 times training rows. Each check has equal total weight. Candidate ties prefer Q then lowest index. Class scores are not probabilities.',
protocol='A=current K4/V4. B adds past Q outputs on frozen H17 histories. C adds local probabilities requiring one recent BF16 block. BF teacher only as label. Check classification predicts actual H17 categories including its deterministic decision. Ranker does not use chosen or current H17 action. H35 tie follows Q then index. A/B conditional on the same recorded gates and histories.',
validation='within and cross_quant: 5 grouped folds by task. cross_bench and both: hold out entire destination benchmark. Each destination check scored once per scenario and model. Pooled, subset and per-task comparisons. 5000 task bootstrap draws for fixed OOF predictions, percentile intervals descriptive, no refitting.',
limits='Agreement with BF16 top position, not final answer benefit. No trajectory replay. Historical H17 edits may affect later K4/V4 states. Only AIME83 and Omni30. Frozen source dataset and ID define a task. No cross-dataset semantic deduplication.')
(O/'design.json').write_text(json.dumps(spec,indent=2))
weights={};splits=[]
def regress(F,y,w,name):
 w=w/w.sum();mu=w@F;std=np.sqrt(np.maximum(0,w@(F*F)-mu**2));std[std<1e-7]=1
 Z=(F-mu)/std;bias=w@y
 beta=np.linalg.solve((Z.T*w)@Z+.01*np.eye(Z.shape[1]),(Z.T*w)@(y-bias))
 weights[name+'_mu']=mu;weights[name+'_scale']=std;weights[name+'_coef']=beta;weights[name+'_bias']=bias
 return lambda z:((z-mu)/std)@beta+bias
def auc(y,s):
 n=int(y.sum());b=len(y)-n
 if not n*b:return None
 _,ids,t=np.unique(s,return_inverse=True,return_counts=True)
 ranks=np.cumsum(t)-(t-1)/2
 return float((ranks[ids[y]].sum()-n*(n+1)/2)/(n*b))
main=[];details=[];byid=[];classes=[];diffs=[]
def score(j,p):
 hit=p[j]==bf[j];orig=q[j]==bf[j];change=p[j]!=q[j]
 return dict(n=len(j),swaps=int(change.sum()),fixed=int(sum(hit&~orig)),spoiled=int(sum(orig&~hit)),other=int(sum(change&~hit&~orig)),miss=int(sum(~change&~orig)),hits=int(hit.sum()),top1_pct=round(100*hit.mean(),4),net=int(hit.sum()-orig.sum()))
def ci(j,g):
 ids=np.unique(tid[j]);d=np.bincount(tid[j],weights=g[j],minlength=len(tasks))[ids];n=np.bincount(tid[j],minlength=len(tasks))[ids]
 a=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=B)
 lo,hi=np.percentile(100*(a@d)/(a@n),[2.5,97.5])
 return dict(tasks=len(ids),delta_pp=round(100*d.sum()/n.sum(),4),lo=round(lo,4),hi=round(hi,4),macro_pp=round(100*np.mean(d/n),4))
with gzip.open(O/'predictions.csv.gz','wt',newline='') as fp,gzip.open(O/'ranking_scores.jsonl.gz','wt') as sf:
 writer=csv.writer(fp);writer.writerow(['event_index','scenario','model','train_mode','test_mode','fold','prediction','category_pred']+labels)
 for src in M:
  for shift in (False,True):
   scenarios=['cross_bench','both'] if shift else ['within','cross_quant']
   bins=['aime','omni'] if shift else list(range(5))
   part=ds if shift else fold
   allpred={}
   for model,cut in cuts.items():
    ccut=2*cut if model!='C' else C.shape[1]
    pred=np.full(N,-999,int);scores=np.zeros_like(T);seen=np.zeros(N,int)
    for f in bins:
        train=(m==src)&(part!=f);test=part==f
        assert not set(tid[train])&set(tid[test])
        name=src+'_'+model+('_bench_' if shift else '_task_')+str(f)
        splits.append(dict(model=name,train=len(idx[train]),test=len(idx[test]),train_ids=json.dumps(sorted(set(tid[train].tolist()))),test_ids=json.dumps(sorted(set(tid[test].tolist())))))
        tr=train[owner];te=test[owner];seen[test]+=1
        rank=regress(X[tr,:cut],Y[tr],1/np.diff(off)[owner[tr]],name+'_rank')
        clf=regress(C[train,:ccut],T[train],np.ones(train.sum()),name+'_cat')
        scores[test]=clf(C[test,:ccut])
        z=np.zeros(len(Y));z[te]=rank(X[te,:cut])
        for i in idx[test]:
            a,b=off[i:i+2];u=z[a:b];pp=pos[a:b]
            j=int(np.argmax(u))
            if (u==u[j]).sum()>1:j=min(np.flatnonzero(u==u[j]),key=lambda k:(pp[k]!=q[i],pp[k]))
            pred[i]=pp[j]
            sf.write(json.dumps([name,int(i),u.tolist()],separators=(',',':'))+'\n')
    assert np.all(seen==1) and np.all(pred!=-999) and np.isfinite(scores).all()
    allpred[model]=pred
    for dest in M:
        scenario=scenarios[int(src!=dest)];j=idx[m==dest]
        base=dict(scenario=scenario,model=model,train=src,test=dest)
        for i in j:writer.writerow([i,scenario,model,src,dest,part[i],pred[i],labels[scores[i].argmax()],*scores[i]])
        for scope,mask in [('all',np.ones(N,bool)),('aime',ds=='aime'),('omni',ds=='omni'),('strict',strict),('strict_same',strict&(field('same_tokens')==1)),('H17_swaps',q!=h17),('proposals',q!=local)]:
            v=j[mask[j]]
            if not len(v):continue
            for method,p in [('learned',pred),('native',q),('H17',h17),('local',local),('second',sec)]:
                details.append(dict(base,scope=scope,method=method,**score(v,p)))
            for l,label in enumerate(labels):
                y=cat[v]==label;sel=scores[v].argmax(1)==l
                classes.append(dict(base,scope=scope,label=label,n=len(v),actual=int(y.sum()),predicted=int(sel.sum()),tp=int(sum(sel&y)),auc=auc(y,scores[v,l])))
        for t in np.unique(tid[j]):
            v=j[tid[j]==t];byid.append(dict(base,task_id=t,**score(v,pred)))
        for ref,p in {'native':q,'H17':h17,'local':local,**{k:v for k,v in allpred.items() if k!=model}}.items():
            g=(pred==bf).astype(int)-(p==bf).astype(int)
            r=dict(base,reference=ref,**ci(j,g));diffs.append(r)
            if ref=='H17':
                a=dict(r,**score(j,pred),h17_net=score(j,h17)['net']);main.append(a)
                print(scenario,dest,model,'net',a['net'],'H17',a['h17_net'],'vs H17 pp',r['delta_pp'],'CI',r['lo'],r['hi'],flush=True)
   np.savez_compressed(O/'models.npz',**weights);save('main',main);save('splits',splits)
assert len(main)==24
for n,r in [('comparisons',diffs),('per_task',byid),('classification',classes),('metrics',details)]:save(n,r)
print('COMPLETE: 31138 checks x 12 predictions. No generation. Local top-position agreement only.')



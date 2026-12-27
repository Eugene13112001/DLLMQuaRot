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
EPS=.001;jobs_map={};C=[]
names='q_q q_local local_q local_local q_gap local_margin q_pair_gap local_pair_gap change_q change_local log_ratio q_rank_local local_rank_q q_ties local_ties local_is_second distance signed_distance pos_q pos_local hidden step log_block same_token mean_shift abs_shift max_shift rms_shift q_mean q_sd local_mean local_sd prev_speed prev_conf prev_gap prev_q_seen prev_local_seen prev_q prev_local prev_same_q prev_same_local'.split()
def features(x,hist,e):
 h=x['hidden'];a=h.index(e['q']);b=h.index(e['local']);p=x['probs'];l=x['local_probs'];t=x['tokens']
 assert len(h)==len(set(h))==len(t)
 alt=min((i for i in range(len(h)) if i!=a),key=lambda i:(-p[i],h[i]))
 e['second']=h[alt]
 recent=hist[-1] if hist and hist[-1]['block']==x['block'] else None
 prev=dict(zip(recent['hidden'],zip(recent['probs'],recent['tokens']))) if recent else {}
 speed=sum(len(y['q']) for y in hist)/max(1,len(hist))
 avg=sum(max(y['probs']) for y in hist)/max(1,len(hist))
 pg=sum(max(y['probs'])-sorted(y['probs'])[-2] if len(y['probs'])>1 else 0 for y in hist)/max(1,len(hist))
 u,v=prev.get(h[a],(0,None));w,z=prev.get(h[b],(0,None))
 delta=np.subtract(l,p)
 C.append([p[a],p[b],l[a],l[b],e['gap'],e['margin'],p[a]-p[b],l[b]-l[a],delta[a],delta[b],math.log((e['margin']+.001)/(e['gap']+.001)),
  1+sum(i>p[b] for i in p),1+sum(i>l[a] for i in l),p.count(max(p)),l.count(max(l)),int(b==alt),abs(h[a]-h[b]),h[b]-h[a],h[a],h[b],len(h),x['step'],math.log1p(x['block']),int(t[a]==t[b]),
  delta.mean(),np.abs(delta).mean(),np.abs(delta).max(),np.sqrt(np.mean(delta**2)),np.mean(p),np.std(p),np.mean(l),np.std(l),speed,avg,pg,int(h[a] in prev),int(h[b] in prev),u,w,int(v==t[a]),int(z==t[b])])

with gzip.open(O/'raw_checks.jsonl.gz','wt') as raw:events=audit()
N=len(events);idx=np.arange(N)
def field(k):return np.array([e[k] for e in events])
q=field('q');bf=field('bf');h17=field('chosen');local=field('local')
m=field('mode');ds=field('ds');strict=field('tie')==0
tasks=sorted(set((j['ds'],j['id']) for j in jobs_map.values()))
folds={}
for d in ['aime','omni']:
 group=[k for k in tasks if k[0]==d]
 for n,i in enumerate(rng.permutation(len(group))):folds[group[i]]=n%5
tid=np.array([tasks.index((e['ds'],e['id'])) for e in events])
fold=np.array([folds[tasks[i]] for i in tid])
save('folds',[dict(task_id=i,ds=d,id=j,fold=folds[d,j]) for i,(d,j) in enumerate(tasks)])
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
def sigmoid(t):return 1/(1+np.exp(-np.clip(t,-35,35)))
models={};splits=[]
def fit(model,train,test,key,sd):
 F=C
 a=F[train];b=F[test];v=y[train];mu=a.mean(0);s=a.std(0);keep=np.flatnonzero(s>1e-8)
 assert len(v)>0
 def scale(z):return np.clip((z[:,keep]-mu[keep])/s[keep],-6,6)
 a,b=scale(a),scale(b);n,p=a.shape
 def store(**kw):
    for k,val in kw.items():models[key+'__'+k]=np.asarray(val)
 store(mean=mu,scale=s,keep=keep)
 base=float(np.log((v.sum()+.5)/(n-v.sum()+.5)))
 if model=='A':
    a=np.column_stack([np.ones(n),a]);w=np.zeros(p+1);w[0]=base
    reg=np.r_[1e-7,np.full(p,.002)]
    for _ in range(25):
        prob=sigmoid(a@w)
        grad=a.T@(prob-v)/n+reg*w
        H=(a.T*(prob*(1-prob)))@a/n+np.diag(reg)
        dw=np.linalg.solve(H,grad)
        w-=dw/max(1,np.max(np.abs(a@dw))/3)
        if np.max(abs(dw))<1e-7:break
    store(coef=w);return sigmoid(b@w[1:]+w[0])
 if model=='B':
    # Histogram Newton boosting. Train quantiles only.
    edges=np.quantile(a,np.arange(1,16)/16,axis=0).T
    bins=np.array([np.searchsorted(e,z,side='left') for e,z in zip(edges,a.T)],np.int32)
    trees=[];u=np.full(n,base);pred=np.full(len(b),base)
    for it in range(48):
        prob=sigmoid(u);g=v-prob;h=prob*(1-prob)
        def grow(ix,jx,depth):
            G=float(g[ix].sum());H=float(h[ix].sum());gain=1e-7;best=None
            if depth<2 and len(ix)>=80:
                for f,row in enumerate(bins):
                    r=row[ix]
                    c=np.bincount(r,minlength=16).cumsum()[:-1]
                    l=np.bincount(r,weights=g[ix],minlength=16).cumsum()[:-1]
                    z=np.bincount(r,weights=h[ix],minlength=16).cumsum()[:-1]
                    score=l*l/(z+3)+(G-l)**2/(H-z+3)-G*G/(H+3)
                    score[(c<40)|(c>len(ix)-40)]=-np.inf
                    t=int(score.argmax())
                    if score[t]>gain:gain=score[t];best=(f,float(edges[f,t]))
            if best is None:
                step=.1*G/(H+3);u[ix]+=step;pred[jx]+=step;return step
            f,k=best;left=a[ix,f]<=k;dest=b[jx,f]<=k
            return [f,k,grow(ix[left],jx[dest],depth+1),grow(ix[~left],jx[~dest],depth+1)]
        trees.append(grow(np.arange(n),np.arange(len(b)),0))
    store(base=base,trees=json.dumps(trees));return sigmoid(pred)
 gen=np.random.default_rng(sd)
 params=[gen.normal(0,1/math.sqrt(max(p,1)),(p,16)),np.zeros(16),gen.normal(0,.1,16),np.array([base])]
 mm=[np.zeros_like(w) for w in params];vv=[np.zeros_like(w) for w in params];step=0
 for epoch in range(12):
    order=gen.permutation(n)
    for st in range(0,n,256):
        j=order[st:st+256];xx=a[j];W,b0,w,b1=params
        z=np.tanh(xx@W+b0);err=(sigmoid(z@w+b1)-v[j])/len(j)
        dz=err[:,None]*w*(1-z*z)
        grads=[xx.T@dz+.001*W,dz.sum(0),z.T@err+.001*w,np.array([err.sum()])]
        step+=1
        for k,r in enumerate(grads):
            mm[k]=.9*mm[k]+.1*r;vv[k]=.999*vv[k]+.001*r*r
            params[k]-=.003*(mm[k]/(1-.9**step))/(np.sqrt(vv[k]/(1-.999**step))+1e-8)
 W,b0,w,b1=params;store(W=W,b0=b0,w=w,b1=b1)
 return sigmoid(np.tanh(b@W+b0)@w+b1)
def sign(j,g):
 a=np.bincount(tid[j],weights=g[j],minlength=len(tasks))[np.unique(tid[j])]
 w=int(sum(a>0));l=int(sum(a<0));n=w+l
 return dict(wins=w,losses=l,ties=len(a)-n,p=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n))
def metrics(j,pred,s):
 u=j[pair[j]]
 return dict(**score(j,pred),in_pair=len(u),outside=len(j)-len(u),pair_auc=auc(y[u].astype(bool),s[u]) if len(u) else None,brier=float(((s[u]-y[u])**2).mean()) if len(u) else None)
C=np.asarray(C,float)
assert C.shape==(N,len(names)) and np.isfinite(C).all()
prop=q!=local;pair=prop&((bf==local)|(bf==q));y=(bf==local).astype(float)
J=idx[prop];assert len(J)==11128
spec=dict(cols=names,seed=seed,models=dict(A='ridge logistic lambda .002',B='histogram logistic boosting 48 trees depth 2 16 bins min leaf 40 L2 3 eta .1',C='MLP tanh 16 Adam 12 epochs lr .003 batch 256 L2 .001'),
 target='Local vs native position when BF teacher picks either. Switch iff probability > .5. Teacher outside pair: excluded from training, AUC and Brier only. Teacher ties prefer Q then lowest index.',
 validation='Five grouped task folds or hold out each benchmark. Pooled: train on both quantizers without identity. Both modes of the same (dataset,id) always held out together. No semantic dedup across benchmarks. H17 frozen histories. Full BF, answer, final length and IDs are excluded as inputs.',
 stats='Top1 and delta_pp on proposals. all_gate_delta_pp on all checks of destination. Fixed/spoiled vs Q. Delta and exact two-sided task sign p vs H17 excluding tied tasks. Holm across 36 comparisons. Descriptive 95% task bootstrap on fixed predictions, 5000 draws without refitting. Exploratory, no end-answer or latency inference.',
 files='event_index zero based in events.csv. features.npz rows in proposal order. Model prefixes in splits.csv. Standardize kept columns with train means and scales, clip +/-6. Tree nodes [feature,threshold,left,right] go left if <=, leaves include shrinkage. A includes intercept first.')
(O/'design.json').write_text(json.dumps(spec,indent=2))
np.savez_compressed(O/'features.npz',X=C[J],cols=names,event_index=J,task=tid[J],fold=fold[J],gain=field('gain')[J],mode=m[J],q=q[J],local=local[J],bf=bf[J],h17=h17[J])
refs={'native':q,'H17':h17,'accept_all':local,'oracle':np.where(local==bf,local,q)}
base=[]
scopes={'all':prop,'aime':ds=='aime','omni':ds=='omni','early':field('block')<4096,'late':field('block')>=4096,'strict_same':strict&(field('same_tokens')==1),'accepted':q!=h17,'rejected':q==h17}
for dest in M:
 for scope,mask in scopes.items():
    j=idx[prop&(m==dest)&mask]
    if not len(j):continue
    for name,p in refs.items():
        row=dict(dest=dest,scope=scope,method=name,**score(j,p))
        base.append(row)
        if scope=='all':print(row)
save('baselines',base)
print('Proposals',len(J),'directional',pair.sum(),'outside',len(J)-pair.sum())
with gzip.open(O/'predictions.csv.gz','wt',newline='') as fp:
 out=csv.writer(fp)
 out.writerow('event_index task ds id dest pass_id source split model model_key q local bf h17 probability choice gain_vs_q gain_vs_h17'.split())
 for src in M+['pooled']:
  for shift in [False,True]:
   part=ds if shift else fold
   split='bench' if shift else 'task'
   for model in 'ABC':
    s=np.full(N,np.nan);keys=np.full(N,'',dtype='U64')
    for f in np.unique(part):
        train=pair&(part!=f)&((m==src)|(src=='pooled'));test=prop&(part==f)
        assert not set(tid[train])&set(tid[test]) and len(np.unique(y[train]))==2
        key=f'{src}_{split}_{model}_{f}';sd=62001+len(splits)
        splits.append(dict(key=key,seed=sd,n_train=train.sum(),n_test=test.sum(),train_tasks=json.dumps(np.unique(tid[train]).tolist()),test_tasks=json.dumps(np.unique(tid[test]).tolist())))
        s[test]=fit(model,train,test,key,sd);keys[test]=key
    assert np.array_equal(np.isfinite(s),prop)
    p=np.where(s>.5,local,q)
    g=(p==bf).astype(int)-(h17==bf).astype(int)
    for i in J:
        out.writerow([i,tid[i],ds[i],events[i]['id'],m[i],events[i]['pass_id'],src,split,model,keys[i],q[i],local[i],bf[i],h17[i],s[i],p[i],int(p[i]==bf[i])-int(q[i]==bf[i]),g[i]])
    for dest in M:
        scenario=('pooled_bench' if shift else 'pooled') if src=='pooled' else ('cross_bench' if shift else 'within') if src==dest else ('both' if shift else 'cross_quant')
        meta=dict(source=src,dest=dest,scenario=scenario,model=model)
        j=idx[prop&(m==dest)]
        r=dict(**meta,**metrics(j,p,s),**ci(j,g),**sign(j,g),h17_net=score(j,h17)['net'],delta_net=int(g[j].sum()),all_gate_delta_pp=100*g[j].sum()/sum(m==dest),added=sum((p[j]!=q[j])&(h17[j]==q[j])),dropped=sum((p[j]==q[j])&(h17[j]!=q[j])))
        assert r['net']==r['h17_net']+r['delta_net']
        main.append(r)
        print(scenario,dest,model,'net',r['net'],'H17',r['h17_net'],'delta pp',r['delta_pp'],'CI',r['lo'],r['hi'],'AUC',r['pair_auc'])
        for scope,mask in scopes.items():
            t=j[mask[j]]
            if len(t):details.append(dict(**meta,scope=scope,**metrics(t,p,s),h17_net=score(t,h17)['net'],delta_net=g[t].sum()))
        for k in np.unique(tid[j]):
            t=j[tid[j]==k]
            byid.append(dict(**meta,task=k,ds=tasks[k][0],id=tasks[k][1],**score(t,p),h17_net=score(t,h17)['net'],delta_net=g[t].sum()))
    save('main',main);save('splits',splits);save('details',details);save('by_task',byid)
    np.savez_compressed(O/'models.npz',**models)
assert len(main)==36 and len(splits)==63
adj=0.
for i,row in enumerate(sorted(main,key=lambda x:x['p'])):
 adj=max(adj,min(1.,(36-i)*row['p']));row['holm36']=adj
save('main',main)
print('H62 complete. Model A logistic B boosting C MLP. Positive delta favors model over H17.')
for r in main:
 print(r['scenario'],r['dest'],r['model'],'delta_net',r['delta_net'],'sign p %.5g Holm %.5g'%(r['p'],r['holm36']))
print('Local BF position agreement only on frozen H17 states. No new generations.')


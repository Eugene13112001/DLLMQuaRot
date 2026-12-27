import os,sys,io,csv,gzip,json,hashlib,zipfile,math,time,platform
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
 if not rows:return
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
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
 base=float(v.mean())
 if model=='B':
    # Histogram Newton boosting. Train quantiles only.
    edges=np.quantile(a,np.arange(1,16)/16,axis=0).T
    bins=np.array([np.searchsorted(e,z,side='left') for e,z in zip(edges,a.T)],np.int32)
    trees=[];u=np.full(n,base);pred=np.full(len(b),base)
    for it in range(48):
        g=v-u;h=np.ones(n)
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
    store(base=base,trees=json.dumps(trees));return u,pred
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
A=Path('h60_offline_20261225_191047_dLg6Qe.zip')
digest=sha(A.read_bytes())
assert digest=='b64b755c4732a270052035ec97291b8f131f0da98b5e499fe03653afa0dc2559'
seed=61001;rng=np.random.default_rng(seed);budgets=(10,20,30)
def readcsv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
with zipfile.ZipFile(A) as z:
 sums={n:h for h,n in (ln.split('  ',1) for ln in z.read('SHA256.txt').decode().splitlines())}
 def get(n):
    b=z.read(n);assert sha(b)==sums[n];return b
 for n in ('events.csv','folds.csv','design.json','source_plan.json','source_protocol.json','SHA256.txt'):
    (O/('h60_'+n)).write_bytes(get(n) if n in sums else z.read(n))
 e=readcsv(get('events.csv'));foldrows=readcsv(get('folds.csv'));design=json.loads(get('design.json'))
 cols=design['abc'];assert len(cols)==54 and design['cols'][:54]==cols
 assert not any(any(t in n for t in ('bf','margin','local','chosen','label','target')) for n in cols)
 with np.load(io.BytesIO(get('features.npz')),allow_pickle=False) as f:
    C=f['checks'][:,:54].copy();fold=f['fold'];tid=f['task']
N=len(e);idx=np.arange(N);M=['qumix_k4v4','dllm_kvq_k4v4']
assert N==31138 and C.shape==(N,54) and np.isfinite(C).all() and len(foldrows)==113
def field(k,dtype=int):return np.array([r[k] for r in e],dtype=dtype)
m=field('mode',str);ds=field('ds',str);g=field('h17_gain');i0=field('q');bf=field('bf');chosen=field('chosen')
y=g.astype(float)
assert np.array_equal(g,(chosen==bf).astype(int)-(i0==bf))
assert np.array_equal(chosen,np.where(field('margin',float)>=.01,field('local'),i0))
key=field('key',str);passes=field('pass_id');tie=field('tie');gap=field('gap',float)
assert len(set(zip(key,passes)))==N
for i,r in enumerate(e):
 a=foldrows[tid[i]];assert (a['id'],a['ds'],int(a['fold']))==(r['id'],r['ds'],fold[i])
for dest,n,f,h in zip(M,[15417,15721],[2216,1758],[1330,1098]):
 v=g[m==dest];assert (len(v),int(sum(v==1)),int(sum(v==-1)))==(n,f,h)
 print('Verified',dest,n,'fixed',f,'spoiled',h,'full net',f-h)
print('CPU H61',sys.version,np.__version__,platform.platform(),'H60',digest)
u=rng.random(N);np.savez_compressed(O/'inputs.npz',features=C,task=tid,fold=fold,tiebreak=u,gain=g)
def pick(s,t,b):
 # Threshold determined strictly on a calibration group of source tasks.
 n=len(s);k=max(1,n*b//100);cut=float(np.sort(s)[-k]);prob=float((k-np.sum(s>cut))/np.sum(s==cut))
 return cut,prob
def top(s,j,b):
 a=np.zeros(N,bool);a[j[np.lexsort((u[j],-s[j]))[:len(j)*b//100]]]=True
 return a
def cap(mask,j,b):
 out=np.zeros(N,bool)
 for t in np.unique(tid[j]):
    v=j[tid[j]==t];assert np.all(np.diff(passes[v])>0)
    used=0
    for n,i in enumerate(v,1):
        if mask[i] and (used+1)*100<=n*b:out[i]=True;used+=1
    assert np.all(np.cumsum(out[v])*100<=np.arange(1,len(v)+1)*b)
 return out
def metrics(v,a):
 s=v[a[v]];h=int(g[v].sum());r=int(g[s].sum());n=len(v)
 return dict(checks=n,calls=len(s),actual_pct=100*len(s)/n,skipped=n-len(s),swaps=int(sum(i0[s]!=chosen[s])),fixed=int(sum(g[s]==1)),spoiled=int(sum(g[s]==-1)),net=r,full_net=h,retained_pct=100*r/h if h>0 else None,delta_native_pp=100*r/n,delta_full_pp=100*(r-h)/n,expected_random_net=len(s)*h/n,top1_pct=100*(sum(i0[v]==bf[v])+r)/n)
cache={}
def bootstrap(j,mask,k):
 ids=np.unique(tid[j]);n=len(ids)
 if k not in cache:
    cache[k]=rng.multinomial(n,np.ones(n)/n,size=5000)
 mat=cache[k]
 def boot(x):return mat@np.bincount(tid[j],weights=x[j],minlength=113)[ids]
 den=boot(g);net=boot(mask*g);num=boot(mask);cnt=boot(np.ones(N));good=den>0
 def ci(a):return np.percentile(a,[2.5,97.5]).tolist() if len(a) else [None,None]
 lo,hi=ci(100*net[good]/den[good]);l,h=ci(100*(net-num*den/cnt)/cnt)
 return dict(tasks=n,retained_lo=lo,retained_hi=hi,positive_draws=int(good.sum()),vs_random_lo_pp=l,vs_random_hi_pp=h)
def idstr(v):return ','.join(map(str,np.unique(tid[v]).tolist()))
spec=dict(seed=seed,H60=digest,features=cols,budgets=budgets,
target='H17 match minus native match with BF16 top on each recorded gate. Fit signed gain -1/0/+1, including off-pair and no-op checks. Inputs restricted to Q and past features before local recomputation.',
training='48 squared-error boosted depth-2 histogram trees, 16 bins, min leaf 40, eta .1, l2=3. Train-only scaling clipped +/-6. Tree nodes [feature, threshold, left, right] left if <=. Add leaf values to base. mean, scale and keep saved with models. No parameter tuning.',
splits='Use H60 task folds and both quantizers. Within/cross_quant train on four of five folds, cross_bench/both on other benchmark. Reserve about 20 percent of source IDs for threshold calibration. No overlapping dataset-ID between fit, calibration and test. No cross-dataset semantic dedup.',
primary='Within mode capped 30 percent. Threshold from held-out calibration, then strict per-trace floor(budget*checks_so_far) cap. First few checks necessarily skipped. Missed calls are not filled. Threshold only has no cap. Top is retrospective per test fold, not deployable. Random expectation is uniform at actual total calls. Oracle uses teacher gain and is diagnostic only.',
stats='5000 task bootstrap draws on fixed predictions. Ratio = sum of selected signed gains over full H17 net, can exceed 100 percent or be negative. Ratio intervals conditional on positive denominator. Difference vs uniform in percentage points of all checks. Exploratory, no multiple testing claims.',
limits='Skipped calls revert to native Q on the frozen H17 state. Later histories still reflect full H17. This does not predict online trajectories, wall time or answer accuracy. AIME83 and Omni30 only.')
(O/'design.json').write_text(json.dumps(spec,indent=2))
main=[];details=[];byid=[];cal=[];scores={};decisions={};random_rows=[]
for dest in M:
 j=idx[m==dest]
 for b in budgets:
    k=len(j)*b//100
    # Uniform draws without replacement of fixed global size.
    a=rng.hypergeometric(sum(g[j]==1),sum(g[j]!=1),k,size=5000)
    loss=rng.hypergeometric(sum(g[j]==-1),sum(g[j]==0),k-a)
    for rule,mask in [('uniform_seeded',top(u,j,b)),('oracle',top(g,j,b)),('small_gap',top(-gap,j,b))]:
        random_rows.append(dict(mode=dest,budget=b,rule=rule,**metrics(j,mask),uniform_lo=float(np.percentile(a-loss,2.5)),uniform_hi=float(np.percentile(a-loss,97.5))))
save('baselines',random_rows)
for src in M:
 for shift in (False,True):
    part=ds if shift else fold
    scenarios=['cross_bench','both'] if shift else ['within','cross_quant']
    bins=['aime','omni'] if shift else list(range(5))
    pred=np.full(N,np.nan);th={b:np.zeros(N,bool) for b in budgets}
    for f in bins:
        source=(m==src)&(part!=f);test=part==f
        reserved=[]
        for d in ('aime','omni'):
            ids=np.unique(tid[source&(ds==d)])
            if len(ids):reserved+=rng.permutation(ids)[:max(1,round(len(ids)*.2))].tolist()
        c=source&np.isin(tid,reserved);train=source&~c
        assert train.any() and c.any() and test.any()
        assert not set(tid[source])&set(tid[test]) and not set(tid[train])&set(tid[c])
        name=src+('_bench_' if shift else '_task_')+str(f)
        _,p=fit('B',train,c|test,name,seed)
        z=np.full(N,np.nan);z[c|test]=p;pred[test]=z[test]
        splits.append(dict(model=name,train=idstr(train),calibrate=idstr(c),test=idstr(test),nfit=int(train.sum()),ncal=int(c.sum()),ntest=int(test.sum())))
        for b in budgets:
            cut,prob=pick(z[c],None,b);th[b][test]=((z>cut)|((z==cut)&(u<prob)))[test]
            cal.append(dict(model=name,budget=b,threshold=cut,tie_probability=prob))
        print('Fit',name,int(train.sum()),'calibration',int(c.sum()),'test',int(test.sum()))
    assert np.isfinite(pred).all()
    for dest in M:
        scenario=scenarios[int(src!=dest)];j=idx[m==dest];tag=scenario+'_'+dest
        scores[tag]=pred[j];scores[tag+'_index']=j
        for b in budgets:
            hindsight=np.zeros(N,bool)
            for f in bins:hindsight|=top(pred,j[part[j]==f],b)
            masks={'capped':cap(th[b],j,b),'threshold':th[b],'top':hindsight}
            for rule,mask in masks.items():
                base=dict(scenario=scenario,train=src,test=dest,budget=b,rule=rule)
                decisions[tag+'_'+str(b)+'_'+rule]=mask[j]
                r=dict(base,**metrics(j,mask),**bootstrap(j,mask,dest));main.append(r)
                if rule=='capped':print(scenario,dest,b,'actual %.2f%%'%r['actual_pct'],'net',r['net'],'/',r['full_net'],'retained %.2f%%'%r['retained_pct'],'uniform expected %.1f'%r['expected_random_net'])
                for label,cond in [('aime',ds=='aime'),('omni',ds=='omni'),('early',field('block')<4096),('late',field('block')>=4096),('strict',tie==0)]:
                    v=j[cond[j]]
                    if len(v):details.append(dict(base,subset=label,**metrics(v,mask)))
                for t in np.unique(tid[j]):
                    v=j[tid[j]==t];byid.append(dict(base,task=int(t),**metrics(v,mask)))
    for n,rows in [('main',main),('by_group',details),('per_task',byid),('thresholds',cal),('splits',splits)]:save(n,rows)
    np.savez_compressed(O/'models.npz',**models);np.savez_compressed(O/'scores.npz',**scores);np.savez_compressed(O/'decisions.npz',**decisions)
assert len(main)==72 and len(splits)==14
with gzip.open(O/'predictions.csv.gz','wt',newline='') as fp:
 w=csv.writer(fp);fields=[str(b)+'_'+rule for b in budgets for rule in ('capped','threshold','top')]
 w.writerow(['scenario','mode','event_index','key','pass_id','gain','score']+fields)
 for scenario in ('within','cross_quant','cross_bench','both'):
    for dest in M:
        tag=scenario+'_'+dest
        for n,i in enumerate(scores[tag+'_index']):
            w.writerow([scenario,dest,i,key[i],passes[i],g[i],scores[tag][n]]+[int(decisions[tag+'_'+k][n]) for k in fields])
print('Within-quantizer results: target, rule, actual %, fixed, spoiled, net/full, retained % [95% CI]')
for x in main:
 if x['scenario']=='within':print(x['test'],x['budget'],x['rule'],round(x['actual_pct'],2),x['fixed'],x['spoiled'],x['net'],x['full_net'],round(x['retained_pct'],1),x['retained_lo'],x['retained_hi'])
print('COMPLETE: 31138 frozen checks. Local BF agreement only. No GPU or new generations.')




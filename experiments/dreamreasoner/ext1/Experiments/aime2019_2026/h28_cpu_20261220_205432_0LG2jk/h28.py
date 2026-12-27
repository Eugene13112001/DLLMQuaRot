import csv,gzip,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
O=Path(__file__).resolve().parent
D=O/'snapshot'
def read(n):
    with (D/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def save(n,r):
    with (O/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader();w.writerows(r)
def key(r):return tuple(r[k] for k in ('ds','id','mode','arm'))
T={key(r):r for r in read('traces') if not r['arm'].startswith('pilot')}
E={}
for r in read('events'):
    E.setdefault(key(r),int(r['start']))
B=defaultdict(list)
with gzip.open(D/'blocks.csv.gz','rt') as f:
    for r in csv.DictReader(f):
        B[key(r)].append([float(r[k]) for k in ('b','width','forced','repeat4','swaps')])
print('Traces',len(T),'excluded by H27',len(read('excluded')))
extra='--raw' in sys.argv
names=['width','forced','repeat4','swaps']
if extra:names+=['top','gap','close','switch']
def details(r):
    p=Path(r['file']).with_suffix('.jsonl.gz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['trace_sha'],p
    A=defaultdict(list);last={}
    with gzip.open(p,'rt') as f:
        for line in f:
            x=json.loads(line)
            if isinstance(x,list):b,_,_,_,ch,h,t,pr=x[:8]
            else:b,ch,h,t,pr=[x[k] for k in ('block','chosen','hidden','tokens','probs')]
            s=sorted(pr,reverse=True)
            gap=s[0]-s[1] if len(s)>1 else 1.
            m=dict(zip(h,t))
            change=sum(last.get(b+j,m[j])!=m[j] for j in ch)/len(ch)
            A[b].append([s[0],gap,int(gap<=.02 and s[0]<=.60),change])
            last.update({b+j:v for j,v in m.items()})
    return A
X=[];Y=[];G=[];P=[];meta=[]
for j,(k,r) in enumerate(T.items()):
    ds,i,m,arm=k
    year=(2024 if int(i)<90 else 2025 if int(i)<2035 else 2026) if ds=='aime' else 0
    a=np.asarray(B[k],float).reshape(-1,5)
    assert (np.diff(a[:,0])==32).all()
    start=E.get(k,-1)
    end=a[:,0].astype(int)+32
    mask=end<=start if start>=0 else np.ones(len(a),bool)
    a=a[mask];end=end[mask]
    if extra and len(a):
        u=details(r)
        a=np.c_[a,[np.mean(u[int(v)],axis=0) for v in a[:,0]]]
    pos=end[9:]
    y=((start-pos)>=0)&((start-pos)<320)
    meta.append(dict(ds=ds,id=i,mode=m,arm=arm,year=year,kind=r['kind'],start=start,
        windows=len(pos),eligible=int(y.any()),full=int(int(r['length'])==int(r['trace_length']))))
    if len(pos):
        z=a[:,1:];cs=np.vstack([np.zeros(z.shape[1]),z.cumsum(0)])
        now=(cs[10:]-cs[7:-3])/3
        prev=(cs[7:-3]-cs[:-10])/7
        X.append(np.c_[np.log1p(pos),now,now-prev,now[:,0]/prev[:,0]])
        Y.extend(y);G.extend([j]*len(pos));P.extend(pos)
    if (j+1)%50==0:print('Read',j+1,'/',len(T))
save('coverage',meta)
X=np.vstack(X);Y=np.array(Y,int);G=np.array(G);P=np.array(P)
cols=['log_position']+names+['delta_'+n for n in names]+['width_ratio']
np.savez_compressed(O/'features.npz',X=X,Y=Y,G=G,P=P,cols=cols)
assert np.isfinite(X).all()
def fit(x,y):
    assert y.min()==0 and y.max()==1
    mu=x.mean(0);sd=x.std(0).clip(.0001)
    a=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-6,6)]
    w=np.where(y,.5/y.sum(),.5/(len(y)-y.sum()))
    b=np.zeros(a.shape[1]);pen=np.eye(len(b))*.05;pen[0,0]=0
    for _ in range(25):
        p=1/(1+np.exp(-(a@b).clip(-35,35)))
        step=np.linalg.solve((a.T*(w*p*(1-p)))@a+pen,a.T@(w*(p-y))+pen@b)
        b-=step
        if abs(step).max()<1e-7:break
    return mu,sd,b
def ap(y,s):
    if not sum(y):return None
    o=np.argsort(-s);tp=y[o].cumsum()
    q=np.flatnonzero(np.r_[np.diff(s[o])!=0,True])
    return float((np.diff(np.r_[0,tp[q]])*tp[q]/(q+1)).sum()/tp[-1])
models={'position':[0],'repeat':[3],'static':[0,1,2,3,4],
        'dynamic':[0,1,2,3,4]+[cols.index('delta_'+n) for n in names[:4]]+[-1]}
if extra:models['extended']=list(range(X.shape[1]))
M=len(meta)
yr=np.array([r['year'] for r in meta])
clean=np.array([r['kind']=='none' and r['full'] and r['windows']>0 for r in meta],dtype=bool)
scores={'old':((X[:,1]<=2+1e-9)&(X[:,3]>=.4-1e-9)).astype(float)}
cut={'old':np.full(M,.5)}
params=[]
for name,ix in models.items():
    score=np.full(len(Y),np.nan);thr=np.full(M,np.nan)
    for yr0 in [2024,2025,2026,0]:
        train=(yr>0)&(yr!=yr0)
        tr=train[G];te=(yr==yr0)[G]
        mu,sd,b=fit(X[tr][:,ix],Y[tr])
        s=((X[:,ix]-mu)/sd).clip(-6,6)@b[1:]+b[0]
        peak=np.full(M,-np.inf)
        np.maximum.at(peak,G,s)
        th=np.quantile(peak[train&clean],.90,method='higher')
        assert np.mean(peak[train&clean]>th)<=.100001
        thr[yr==yr0]=th
        score[te]=s[te]
        params.append(dict(model=name,held_out=yr0,threshold=float(th),features=[cols[v] for v in ix],
            mu=mu.tolist(),sd=sd.tolist(),coef=b.tolist()))
    assert np.isfinite(score).all()
    scores[name]=score;cut[name]=thr
(O/'models.json').write_text(json.dumps(params,indent=2))
np.savez_compressed(O/'scores.npz',**scores)
groups=defaultdict(list)
for j,r in enumerate(meta):
    for arm in [r['arm'],'ALL']:
        groups[r['ds'],r['mode'],arm].append(j)
pred=[];summary=[]
for name,s in scores.items():
    alarms=s>cut[name][G]
    first=np.full(M,99999);np.minimum.at(first,G[alarms],P[alarms])
    hit=np.bincount(G[alarms&(Y==1)],minlength=M)>0
    start=np.array([r['start'] for r in meta])
    lead=start-first
    fired=first!=99999
    timely=fired&(lead>=0)&(lead<320)
    for j,r in enumerate(meta):
        pred.append(dict(**r,model=name,threshold=cut[name][j],first=int(first[j]) if fired[j] else '',
            lead=int(lead[j]) if fired[j] and start[j]>=0 else '',hit=int(hit[j]),timely=int(timely[j])))
    for (ds,m,arm),ids in sorted(groups.items()):
        mask=np.zeros(M,bool);mask[ids]=True
        ok=mask&clean
        eligible=mask&np.array([bool(r['eligible']) for r in meta])
        terminal=eligible&np.array([r['kind']=='terminal' for r in meta])
        f=mask[G];y=Y[f]
        r=dict(ds=ds,mode=m,arm=arm,model=name,n=len(ids),windows=len(y),
            prevalence=y.mean() if len(y) else None,AP=ap(y,s[f]),
            events=sum(mask&(start>=0)),eligible=sum(eligible),hit=sum(eligible&hit),
            first_hit=sum(eligible&timely),lead32=sum(eligible&timely&(lead>=32)),
            terminal_eligible=sum(terminal),terminal_first_hit=sum(terminal&timely),
            clean=sum(ok),false=sum(ok&fired),alerts=sum(alarms[f]),true_windows=sum(alarms[f]&y))
        summary.append(r)
        if arm=='ALL' and m!='bf16':
            print(ds,m,name,'AP',round(r['AP'] or 0,4),'first',r['first_hit'],'/',r['eligible'],
                  'any',r['hit'],'FP',r['false'],'/',r['clean'])
save('predictions',pred);save('summary',summary)
print('COMPLETE',len(meta),len(Y),'positive windows',Y.sum())

import csv,gzip,hashlib,json,math,os,platform,re,sys,time,zipfile
from pathlib import Path
import numpy as np
B=Path.cwd()
D=Path(__file__).resolve().parent
R=B/'dream_aime90_bf_rank_k4v4_v1'
F=B/'dream_aime89_native_bf16_arithmetic_v1'
H=B/'dream_h17_recent32_margin01_24576_v1'
J=B/'dream_h20_h17_split4096_24576_v1'
modes=['qumix_k4v4','dllm_kvq_k4v4']
ids=[i for i in [*range(60,90),*range(2005,2065)] if i!=62]
windows=[32,64,128,256,512]
files={}
def sha(b):return hashlib.sha256(b).hexdigest()
def get(f):
    b=f.read_bytes()
    files[str(f)]=dict(path=str(f),size=len(b),sha256=sha(b))
    return b
def read(f):return json.loads(get(f))
def save(name,rows):
    if not rows:return
    with (D/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def meta(i,m):return dict(id=i,mode=m,year=2024 if i<90 else 2025 if i<2035 else 2026)
def prompt_features(s):
    return dict(chars=len(s),words=len(s.split()),digits=sum(x.isdigit() for x in s),
        numbers=len(re.findall(r'\d+',s)),operators=sum(s.count(x) for x in '+-=*/^<>'),
        latex=s.count(chr(92)),brackets=sum(s.count(x) for x in '({['))
def snapshot(rows):
    a=np.array(rows,float)
    names='take top hidden_avg gap close low forced gate churn jump'.split()
    out={k:float(v) for k,v in zip(names,a.mean(0))}
    out.update(top_sd=a[:,1].std(),gap_sd=a[:,3].std(),top_min=a[:,1].min(),
        top_shift=a[-1,1]-a[0,1],passes=len(rows))
    return out
def trace(f,d):
    data=get(f)
    if d.get('trace_sha'):assert sha(data)==d['trace_sha'],f
    pos={}; rows=[]; snaps={}; prefix=[]; prev={}; last=None; checkpoints={}
    gate_at=swap_at=None
    for line in gzip.decompress(data).splitlines():
        x=json.loads(line)
        if isinstance(x,list):b,s,q,_,ch,h,t,p=x[:8]
        else:b,s,q,ch,h,t,p=(x[k] for k in ('block','step','q','chosen','hidden','tokens','probs'))
        assert len(h)==len(t)==len(p) and len(ch)==len(q)>0 and set(ch)<=set(h),f
        n=len(pos)
        if n<512:
            if b!=last:prev={}
            now=dict(zip(h,zip(t,p)))
            assert all(0<=v<=1 for v in p)
            v=sorted(p,reverse=True); top=v[0]; gap=top-v[1] if len(v)>1 else 1.
            gate=b>=32 and len(q)==1 and len(v)>1 and top<=.60 and gap<=.02
            common=prev.keys() & now.keys()
            change=sum(prev[j][0]!=now[j][0] for j in common)/max(1,len(common))
            jump=sum(abs(prev[j][1]-now[j][1]) for j in common)/max(1,len(common))
            rows.append([len(q),top,sum(p)/len(p),gap,gap<=.02,top<=.6,top<.9,gate,change,jump])
            if len(rows)==1:snaps['first']=snapshot(rows)
            if gate and gate_at is None:gate_at=n
            if ch!=q and swap_at is None:swap_at=n
            if 'gate128' not in snaps:
                prefix.append([b,s,q,h,t,p])
                if gate or n+len(q)>=128:
                    snaps['gate128']=snapshot(rows)
                    checkpoints['gate128']=n if gate else n+len(q)
            for w in windows:
                if n<w<=n+len(q):
                    snaps[str(w)]=snapshot(rows)
                    checkpoints[str(w)]=n+len(q)
            last=b;prev=now
        for j in ch:
            assert b+j>=0 and b+j not in pos,f
            pos[b+j]=t[h.index(j)]
    assert all(pos.get(j)==z for j,z in enumerate(d['token_ids'])),f
    return snaps,prefix,checkpoints,gate_at,swap_at
def auc(y,v):
    a=v[y==1];b=v[y==0]
    if not len(a)*len(b):return None
    diff=a[:,None]-b[None,:]
    return float((diff>0).mean()+.5*(diff==0).mean())
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
def fit(X,y,train,logistic):
    mu=X[train].mean(0);sd=X[train].std(0);sd[sd<1e-8]=1
    Z=np.column_stack([np.ones(len(X)),(X-mu)/sd])
    A=Z[train];v=y[train];P=np.eye(A.shape[1]);P[0,0]=0
    if logistic:
        w=np.zeros(A.shape[1])
        for _ in range(50):
            p=1/(1+np.exp(-np.clip(A@w,-30,30)))
            step=np.linalg.solve(A.T@(A*(p*(1-p))[:,None])+5*P,A.T@(p-v)+5*P@w)
            w-=step
            if np.linalg.norm(step)<1e-8:break
        pred=1/(1+np.exp(-np.clip(Z@w,-30,30)))
    else:
        w=np.linalg.solve(A.T@A+20*P,A.T@v)
        pred=Z@w
    return pred,mu,sd,w
def oof(group,y,cols,logistic,label):
    X=np.array([[r[k] for k in cols] for r in group],float)
    yrs=np.array([r['year'] for r in group])
    scores=np.full(len(y),np.nan)
    for yr in sorted(set(yrs)):
        tr=yrs!=yr
        pred,mu,sd,w=fit(X,y,tr,logistic)
        scores[~tr]=pred[~tr]
        models.append(dict(mode=group[0]['mode'],label=label,held_out=int(yr),
            features=cols,mean=mu.tolist(),sd=sd.tolist(),weights=w.tolist(),
            train_ids=[r['id'] for r in group if r['year']!=yr]))
    assert np.isfinite(scores).all()
    return scores
def run():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    print('H21 CPU',platform.python_version(),np.__version__,time.ctime())
    for folder in (H,J):assert (folder/'FINISHED').is_file(),folder
    paired=get(J/'paired.csv')
    (D/'source_paired.csv').write_bytes(paired)
    pairs={(int(x['id']),x['mode']):x for x in csv.DictReader(paired.decode('utf-8-sig').splitlines())}
    assert len(pairs)==166
    feats=[]; labels=[]; snapshots={}; prompts=[]; fields={}
    for i in ids:
        bf=read(F/f'{i}_bf16_control.json')
        assert bf['id']==i
        long=int(len(bf['token_ids'])>=4096)
        k=read(B/'dream_kvq4_trace_dreamreasoner_aime90_v1'/f'kvq_{i}.json')
        prompt=k['meta']['prompt']
        assert isinstance(prompt,str)
        pf=prompt_features(prompt)
        prompts.append(dict(id=i,sha256=sha(prompt.encode()),**pf))
        for m in modes:
            base=meta(i,m)
            f=R/f'{i}_{m}_control.json';d=read(f)
            assert (d['id'],d['mode'],d['name'])==(i,m,'control')
            sn,pre,cp,gate,sw=trace(f.with_suffix('.jsonl.gz'),d)
            assert sw is None
            if 'gate128' not in sn:raise ValueError(('short prefix',i,m))
            info=dict(**base,bf_ge4096=long,bf_observed_tokens=len(bf['token_ids']),gate_first512=gate)
            if (i,m) in pairs:
                j=pairs[i,m];g=H/f'{i}_{m}.json';a=read(g)
                assert a['budget']==24576 and (a['id'],a['mode'])==(i,m)
                assert int(j['control'])==a['control'] and int(j['h17'])==a['correct']
                assert (j['group']=='long')==bool(long),(i,j['group'],long)
                _,pre2,_,_,swap=trace(g.with_suffix('.jsonl.gz'),a)
                if pre!=pre2:
                    (D/f'prefix_mismatch_{i}_{m}.json').write_text(json.dumps([pre,pre2]))
                assert pre==pre2,('predecision mismatch',i,m)
                info.update(control=int(j['control']),h17=int(j['h17']),delta=int(j['h17'])-int(j['control']),
                     first_swap_in512=swap,h17_checks=a['checks'],h17_changed=a['changed'])
            sn['dynamic']=sn['gate128']
            labels.append(info)
            snapshots[i,m]={}
            for name,x in [('prompt',{}),*sn.items()]:
                vec=x if name=='dynamic' else {**pf,**x}
                fields[name]=list(vec)
                snapshots[i,m][name]=vec
                feats.append(dict(**base,window=name,observed=cp.get(name,0),**vec))
        if len(labels)%20==0:print('Verified controls',len(labels),'/178')
    assert len(labels)==178 and sum('delta' in r for r in labels)==166
    save('features',feats);save('labels',labels);save('prompts',prompts)
    print('Verified 178 control traces + 166 H17 traces; BF16 length labels 89 IDs')
    length=[];policies=[];predictions=[];folds=[];signals=[]
    for m in modes:
        print('\n===',m,'===')
        rows=[r for r in labels if r['mode']==m]
        paired_rows=[r for r in rows if 'delta' in r]
        assert len(paired_rows)==83
        for name in ['prompt','first','32','64','128','256','512','dynamic','gate128']:
            group=[dict(**r,**snapshots[r['id'],m][name]) for r in rows if name in snapshots[r['id'],m]]
            y=np.array([r['bf_ge4096'] for r in group])
            p=oof(group,y,fields[name],True,'length_'+name)
            for r,v in zip(group,p):
                predictions.append(dict(**meta(r['id'],m),window=name,target='length',truth=r['bf_ge4096'],score=v,decision=int(v>=.5)))
            within=[]
            for yr in [2024,2025,2026,0]:
                mask=np.array([yr==0 or yr==r['year'] for r in group])
                z=y[mask];v=p[mask]
                res=dict(mode=m,window=name,year=yr,n=len(z),long=int(z.sum()),auc=auc(z,v),
                    accuracy=((v>=.5)==z).mean(),brier=((v-z)**2).mean(),
                    tp=int(((v>=.5)&(z==1)).sum()),fp=int(((v>=.5)&(z==0)).sum()),
                    tn=int(((v<.5)&(z==0)).sum()),fn=int(((v<.5)&(z==1)).sum()))
                if yr and res['auc'] is not None:within.append(res['auc'])
                if yr==0:res['macro_auc']=float(np.mean(within))
                length.append(res)
                if yr==0:print(f"{name:9} n={len(z)} AUC={res['auc']:.3f} yearAUC={res['macro_auc']:.3f} acc={res['accuracy']:.3f} Brier={res['brier']:.3f}")
            if name not in ('gate128','prompt','first','dynamic'):continue
            g=[r for r in group if 'delta' in r]
            c=np.array([r['control'] for r in g]);h=np.array([r['h17'] for r in g])
            delta=h-c
            v=p[[('delta' in r) for r in group]]
            u=oof(g,delta,fields[name],False,'benefit_'+name)
            for r,s in zip(g,u):
                predictions.append(dict(**meta(r['id'],m),window=name,target='benefit',truth=r['delta'],score=s,decision=int(s>0)))
            if name=='gate128':
                for col in fields[name]:
                    means=[float(np.mean([r[col] for r in g if r['delta']==k])) for k in [-1,0,1]]
                    signals.append(dict(mode=m,feature=col,harm=means[0],neutral=means[1],help=means[2]))
            choices={'length_'+name:v>=.5,'benefit_'+name:u>0}
            if name=='gate128':
                choices.update(always=np.ones(len(c),bool),never=np.zeros(len(c),bool),
                    oracle_BF_length=np.array([bool(r['bf_ge4096']) for r in g]))
            for policy,apply in choices.items():
                answer=np.where(apply,h,c)
                fixed=int((answer>c).sum());lost=int((answer<c).sum())
                win=int((answer>h).sum());loss=int((answer<h).sum())
                item=dict(mode=m,policy=policy,n=len(g),enabled=int(apply.sum()),control=int(c.sum()),h17=int(h.sum()),
                    correct=int(answer.sum()),fixed=fixed,spoiled=lost,vs_H17_wins=win,vs_H17_losses=loss,
                    checks=sum(r['h17_checks'] for r,t in zip(g,apply) if t),
                    swaps=sum(r['h17_changed'] for r,t in zip(g,apply) if t),
                    mcnemar_descriptive=exact(fixed,lost))
                policies.append(item)
                print(f"{policy:20} {item['correct']}/83 fixed={fixed} spoiled={lost} on={item['enabled']} checks={item['checks']}")
                for r,t,z in zip(g,apply,answer):
                    folds.append(dict(**meta(r['id'],m),policy=policy,enabled=int(t),correct=int(z),
                        control=r['control'],h17=r['h17'],delta=r['delta']))
    for name,obj in [('length_scores',length),('policy_scores',policies),('predictions',predictions),
                     ('policy_by_id',folds),('feature_groups',signals)]:save(name,obj)
    (D/'models.json').write_text(json.dumps(models,indent=1))
    print('Exploratory leave-one-year-out. BF length oracle is retrospective only. No timing claims.')
models=[]
try:run()
finally:save('sources',list(files.values()))

"""H162 pre-choice scores. No historical outcomes enter the attention features."""
from pathlib import Path
import numpy as np
import csv,gzip,hashlib,io,json,sys,zipfile,os
from collections import defaultdict,Counter
from statistics import mean
def read(p):
    with gzip.open(p,'rb') as f:yield from map(json.loads,f)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,b):
    f=p.with_suffix(p.suffix+'.tmp')
    f.write_bytes(b if isinstance(b,bytes) else b.encode())
    f.replace(p)
def table(p,rows):
    s=io.StringIO()
    if rows:
        w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    write(p,s.getvalue())
def auc(y,x):
    y=np.asarray(y);x=np.asarray(x)
    a=x[y==1];b=x[y==0]
    if not len(a)*len(b):return None
    b=np.sort(b)
    return float((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')).mean()/(2*len(b)))
def sign(rows):
    tasks=defaultdict(list)
    for k,v in rows:tasks[k].append(v)
    y=np.array([mean(v) for v in tasks.values()])
    if not len(y):return {}
    rng=np.random.default_rng(162)
    ci=np.quantile(rng.choice(y,(5000,len(y))).mean(1),[.025,.975])
    z=abs(y.sum());n=0
    for _ in range(50):
        n+=int((abs((rng.integers(0,2,(400,len(y)))*2-1)@y)>=z-1e-10).sum())
    return dict(tasks=len(y),task_mean=float(y.mean()),lo=float(ci[0]),hi=float(ci[1]),p=(n+1)/20001)
def features(w,v,m,a,r):
    L,R=r['L'],r['R'];h=a['hidden'];i=h.index(L);j=h.index(R)
    lr=w[:,:,L,R];rl=w[:,:,R,L]
    z=np.log((rl+1e-12)/(lr+1e-12))
    weighted=rl*v[:,:,L]-lr*v[:,:,R]
    f=dict(pL=a['probs'][i],pR=a['probs'][j],dist=R-L,edge=int(R>=24),masks=len(h),
           same=int(a['tokens'][i]==a['tokens'][j]),direction=float(z.mean()),value_direction=float(weighted.mean()))
    for pos,k in [(L,'L'),(R,'R')]:
        f['hidden'+k]=float(w[:,:,pos,[j for j in h if j!=pos]].sum(-1).mean())
        f['history'+k]=float(m[:,:,pos,1].mean())
    for name,y in [('RL',rl),('LR',lr),('logratio',z),('value',weighted)]:
        for i,b in enumerate(np.array_split(y,4,axis=0)):
            f[name+str(i)]=float(b.mean())
    return f,z,rl,lr,weighted
def replay(root):
    idx=defaultdict(list)
    for r in read(root/'input/records.jsonl.gz'):idx[r['job']].append(r)
    evidence=[];stats=[];records=[];positions=[];heads=[];state=[]
    for a in read(root/'input/jobs.jsonl.gz'):
        k=a['job'];d=root/'results'/k
        if not (d/'done.json').exists():continue
        info=json.loads((d/'state.json').read_bytes())
        state.append(dict(job=k,uid=a['uid'],mode=a['mode'],length=a['position_start']+32,status=info['status'],
            max_dp=info['max_dp'],token_diffs=info['token_mismatch'],rel_error=max(info['av_relative_error']),sha256=json.loads((d/'done.json').read_bytes())['attention.npy.gz']))
        with np.load(d/'block.npz',allow_pickle=False) as npz:
            w,v,m=[npz[x] for x in ('weights','value_norm','mass')]
        assert w.shape==(36,32,32,32) and np.isfinite(w).all() and np.max(abs(m.sum(-1)-1))<2e-5
        seen={}
        for rec in idx[k]:
            r=rec.copy()
            pair=(r['L'],r['R'])
            if pair not in seen:
                f,z,rl,lr,wv=features(w,v,m,a,r)
                seen[pair]=(f,len(heads))
                positions.append(dict(job=k,L=pair[0],R=pair[1],index=len(heads)))
                heads.append(np.stack([z,rl,lr,wv]))
            f,ix=seen[pair]
            r['non_digit']=int(all(not 15<=a['tokens'][a['hidden'].index(pos)]<=24 for pos in pair))
            assert r.pop('tokens')==a['tokens'] and r.pop('probs')==a['probs']
            r.update(f);r.update(index=ix,verified=info['status']=='PASS',bench=r['uid'].split('/')[0])
            r['fold']=int(hashlib.sha256(r['uid'].encode()).hexdigest()[:10],16)%5
            records.append(r)
    table(root/'jobs.csv',state);table(root/'attention_index.csv',positions)
    if not heads:raise RuntimeError('No jobs committed yet')
    mats=np.stack(heads)
    np.savez_compressed(root/'heads.npz',log_RL_LR=mats[:,0],RL=mats[:,1],LR=mats[:,2],value_gap=mats[:,3])
    table(root/'records.csv',records)
    op=[];pairs=[];other={}
    for r in records:
        if r['family']=='fork':other[r['id'],r['arm']]=r;continue
        if not r['verified']:continue
        r=r.copy()
        if r['first']=='left':
            r['flip']=int(str(r['prior'])!=r['post'])
            r['fix']=int(str(r['truth'])==r['post'])-int(r['truth']==r['prior'])
            r['wrong_now']=int(r['truth']!=r['prior'])
        op.append(r)
    for (i,arm),a in other.items():
        if arm!='A' or (i,'B') not in other:continue
        b=other[i,'B']
        assert a['job']==b['job'] and a['first']!=b['first']
        if not (a['verified'] and b['verified']):continue
        l,r=(a,b) if a['first']=='left' else (b,a)
        p=a.copy()
        p.update(Lfirst_Rchanges=l['early'],Rfirst_Lchanges=r['early'],mutual=int(l['early'] and r['early']),
                 sensitivity=l['early']-r['early'],write_gap=l['change']-r['change'],
                 left_gain=None if a['delta'] is None else a['delta']*(1 if b['first']=='left' else -1))
        if p['sensitivity']:p['right_sensitive']=int(p['sensitivity']>0)
        if p['primary']:p['prefer_left']=int(p['left_gain']>0) if p['left_gain'] else None
        pairs.append(p)
    table(root/'operand.csv',op);table(root/'forks.csv',pairs)
    def unique(rows):
        return list({(r['job'],r['L'],r['R']):r for r in reversed(rows)}.values())
    op=unique(sorted(op,key=lambda r:r['first']!='left'))
    left=[r for r in op if r['first']=='left']
    f=[r for r in pairs if r['pick'] and r['conflict']]
    rated=[r for r in f if r['primary']]
    def splits(sample):
        for mode in ('all','Q','K'):
            for kind in ('all','Pure','Mixed','unlabelled'):
                s=[r for r in sample if mode in ('all',r['mode']) and kind in ('all',r['kind'])]
                if s:yield mode,kind,s
    def add(test,group,sample,func):
        for mode,kind,s in splits(sample):
            v=[(r['uid'],float(func(r))) for r in s]
            stats.append(dict(test=test,group=group,mode=mode,kind=kind,n=len(s),mean=mean(t[1] for t in v),positive=sum(t[1]>0 for t in v),negative=sum(t[1]<0 for t in v),**sign(v)))
    add('A','operand_R_to_L_log_ratio',op,lambda r:r['direction'])
    add('A','dependent_only',[r for r in op if r['dependent']],lambda r:r['direction'])
    add('A','independent_only',[r for r in op if not r['dependent']],lambda r:r['direction'])
    for edge in (0,1):
        a=[r for r in left if r['edge']==edge]
        add('D','edge' if edge else 'interior',a,lambda r:r['fix'])
        add('D','edge_direction' if edge else 'interior_direction',a,lambda r:r['direction'])
    add('C','digit_accuracy_change',left,lambda r:r['fix'])
    add('E','sensitivity_times_direction',f,lambda r:r['sensitivity']*r['direction'])
    add('E','one_sided_hit_minus_half',[r for r in f if r['sensitivity']],lambda r:np.sign(r['direction'])*r['sensitivity']/2)
    for label,subset in [('non_digit',[r for r in f if r['non_digit']]),('code',[r for r in f if r['bench']=='lcb']),('strict',[r for r in f if r['strict']])]:
        add('E',label+'_sensitivity',subset,lambda r:r['sensitivity']*r['direction'])
    for label,group in [('primary',rated),('strict',[r for r in rated if r['strict']]),('isolated',[r for r in rated if r['no_follow']])]:
        add('G',label+'_left_vs_right',group,lambda r:r['left_gain'])
        add('G',label+'_direction_vs_K4V4',group,lambda r:r['delta']*int((r['direction']>0)==(r['B']==r['L']) and r['direction']!=0))
        add('G',label+'_BF_position_vs_K4V4',group,lambda r:r['delta'])
    for label,sample in [('operand',op),('dependent',[r for r in op if r['dependent']]),('directional_forks',[r for r in f if r['sensitivity']]),('corrected_digits',[r for r in left if r['fix']>0]),('unchanged_correct_digits',[r for r in left if r['fix']==0 and not r['wrong_now']])]:
        for mode,kind,s in splits(sample):
            by=defaultdict(list)
            for r in s:by[r['uid']].append(mats[r['index'],0]*(r.get('sensitivity',1)))
            x=np.stack([np.mean(o,axis=0) for o in by.values()])
            val=x.mean(0);pos=(x>0).sum(0)
            for l,h in np.ndindex(val.shape):
                evidence.append(dict(test='B',group=label,mode=mode,kind=kind,layer=l,head=h,tasks=len(x),
                 task_mean=float(val[l,h]),positive=int(pos[l,h]),negative=int((x[:,l,h]<0).sum())))
    table(root/'B_heads.csv',evidence)
    for name,sample in [('C_wrong_before',left),('D_edge',[r for r in left if r['edge']]),('D_interior',[r for r in left if not r['edge']])]:
        for mode,kind,u in splits(sample):
            s1=defaultdict(list);s0=defaultdict(list)
            for item in u:(s1 if item['wrong_now'] else s0)[item['uid']].append(item['direction'])
            diffs=[(uid,mean(s1[uid])-mean(s0[uid])) for uid in sorted(set(s1)&set(s0))]
            if diffs:
                stats.append(dict(test=name[0],group=name,mode=mode,kind=kind,n=len(diffs),mean=mean(z for k,z in diffs),positive=sum(z>0 for k,z in diffs),negative=sum(z<0 for k,z in diffs),**sign(diffs)))
    transfer(root,op,left,f,rated,stats)
    for label in set(d['test'] for d in stats):
        z=sorted([d for d in stats if d['test']==label],key=lambda d:d['p'])
        prev=0
        for i,d in enumerate(z):
            prev=max(prev,min(1,d['p']*(len(z)-i)));d['holm']=prev
    table(root/'contrasts.csv',stats)
    report=['H162 | frozen K4/V4 | PASS only in analysis',f'Jobs {len(state)} REVIEW {sum(t["status"]!="PASS" for t in state)}',
      f'Unique operand inputs {len(op)}, operand-first {len(left)}, forks {len(pairs)}, conflict representatives {len(f)}, primary graded {len(rated)}',
      'B descriptive per head in B_heads.csv. F transfer metrics in transfer.csv. Full matrices remain in results/<job>/attention.npy.gz.']
    report+=[f"{d['test']} {d['group']} n={d['n']} tasks={d['tasks']} +{d['positive']} -{d['negative']} mean={d['task_mean']:.5g} Holm={d['holm']:.4g}" for d in stats if d['mode']==d['kind']=='all']
    report+=['Observational. Correction of an arithmetic digit is not accuracy of the final answer. No intervention forcing the last step.']
    write(root/'report.txt','\n'.join(report)+'\n')
    print('\n'.join(report))
    return len(state)

def transfer(root,op,left,f,rated,stats):
    base=['pL','pR','dist','edge','masks','same']
    att=['direction','value_direction','hiddenL','hiddenR','historyL','historyR']+[k+str(i) for k in ('RL','LR','logratio','value') for i in range(4)]
    out=[];predictions=[];models=[]
    for target,data in [('dependent',op),('flip',left),('wrong_now',left),('mutual',f),('right_sensitive',f),('prefer_left',rated)]:
        for mode,source in [('Q','K'),('K','Q')]:
            for typ,cols in [('baseline',base),('attention',att),('combined',base+att)]:
                preds=[]
                for fold in range(5):
                    tr=[r for r in data if r.get(target)!=None and r['mode']==source and r['fold']!=fold]
                    te=[r for r in data if r['mode']==mode and r['fold']==fold]
                    if not te or len(set(r[target] for r in tr))<2:continue
                    assert not set(r['uid'] for r in tr)&set(r['uid'] for r in te)
                    def X(rows):return np.array([[r[k] for k in cols] for r in rows],dtype=float)
                    x=X(tr);y=np.array([r[target] for r in tr],float)
                    n=Counter(r['uid'] for r in tr)
                    wt=np.array([1/n[r['uid']] for r in tr]);wt/=wt.sum()
                    mu=wt@x;std=np.sqrt(wt@(x-mu)**2).clip(1e-8)
                    x=np.clip((x-mu)/std,-6,6);center=float(wt@y)
                    b=np.linalg.solve((x.T*wt)@x+np.eye(len(cols))*.1,(x.T*wt)@(y-center))
                    scores=np.clip((X(te)-mu)/std,-6,6)@b+center
                    common=dict(target=target,source=source,mode=mode,model=typ)
                    models.append(dict(**common,fold=fold,features=cols,mean=mu.tolist(),scale=std.tolist(),coef=b.tolist(),intercept=center,train_tasks=sorted(n)))
                    for r,sc in zip(te,scores):
                        preds.append((r,float(sc)))
                        predictions.append(dict(**common,fold=fold,job=r['job'],id=r['id'],uid=r['uid'],kind=r['kind'],score=sc,label=r.get(target)))
                for kind in ('all','Pure','Mixed','unlabelled'):
                    sample=[(r,x) for r,x in preds if kind in ('all',r['kind'])]
                    if not sample:continue
                    labels=[(r[target],x) for r,x in sample if r.get(target)!=None]
                    res=dict(**common,kind=kind,n=len(sample),tasks=len({r['uid'] for r,x in sample}),graded=len(labels),
                       positives=sum(y for y,x in labels),auc=auc([y for y,x in labels],[x for y,x in labels]))
                    if target=='prefer_left':
                        gain=[(r['uid'],r['delta']*int((x>.5)==(r['B']==r['L']) and x!=.5)) for r,x in sample]
                        res.update(gains=sum(v>0 for _,v in gain),losses=sum(v<0 for _,v in gain))
                        stats.append(dict(test='G',group='transfer_'+typ,mode=mode,kind=kind,n=len(gain),mean=mean(z for _,z in gain),positive=res['gains'],negative=res['losses'],**sign(gain)))
                    out.append(res)
    table(root/'transfer.csv',out);table(root/'predictions.csv',predictions)
    write(root/'models.json',json.dumps(models,allow_nan=False))
def finish(root,partial):
    n=replay(root)
    if partial:return
    assert n==int((root/'COLLECTED').read_text())
    import shutil
    if shutil.disk_usage(root).free<(20<<30)+(512<<20):raise SystemExit(75)
    paths=sorted(p for p in root.iterdir() if p.is_file() and (p.suffix in {'.csv','.py','.sh','.json','.npz','.md','.sha256'} or p.name=='report.txt') and not p.name.startswith('h162_summary'))
    paths+=sorted((root/'input').iterdir())
    # Per-job hashes bind the larger matrix files without making a second copy.
    paths+=sorted(p for p in (root/'results').glob('*/*') if p.name in ('state.json','done.json'))
    text=''.join(digest(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in paths)
    write(root/'SHA256.txt',text)
    temp=root/'h162_summary.zip.tmp';dst=root/'h162_summary.zip'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in paths+[root/'SHA256.txt']:z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(dst)
    write(root/'h162_summary.zip.sha256',digest(dst)+'  '+dst.name+'\n')
    write(root/'FINISHED',str(n)+'\n')
    print('H162 ZIP OK',dst,digest(dst))
if __name__=='__main__':finish(Path(sys.argv[1]).resolve(),'--partial' in sys.argv)

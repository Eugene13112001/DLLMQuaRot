"""H163: frozen H162 attention. Python 3.11 + NumPy, CPU only."""
import os,sys,io,gzip,zipfile,hashlib,time,shutil,csv,json,math,platform,traceback
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

EXPECTED='41c75322c5a2a23590edcb7816a14d0ece81dd4503c4c33066fd36bd0192e90b'
G=2**30
S=Path(__file__).resolve()
O=S.parent
C=O/'cache'
B=Path(sys.argv[1]).resolve()
R=O/'tables'
def check(b,*msg):
    if not b: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,b):
    t=p.with_name(p.name+'.part')
    t.write_bytes(b if isinstance(b,bytes) else b.encode())
    t.replace(p)
def save(p,**arr):
    b=io.BytesIO()
    np.savez(b,**arr)
    atomic(p,b.getvalue())
def table(name,rows):
    s=io.StringIO()
    if rows:
        w=csv.DictWriter(s,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    atomic(R/(name+'.csv'),s.getvalue())
def disk():
    if shutil.disk_usage(O).free < 21*G: raise RuntimeError('Less than 21 GiB free; rerun after freeing space')
def src():
    check((B/'FINISHED').exists() and (B/'COLLECTED').exists(),'H162 unfinished')
    path=B/'h162_summary.zip'
    check(sha(path)==EXPECTED,'H162 archive SHA256 mismatch')
    with zipfile.ZipFile(path) as z:
        def rows(n):return list(csv.DictReader(io.StringIO(z.read(n+'.csv').decode('utf-8-sig'))))
        jobs={a['job']:a for a in map(json.loads,gzip.decompress(z.read('input/jobs.jsonl.gz')).splitlines())}
        index=rows('attention_index')
        with np.load(io.BytesIO(z.read('heads.npz')),allow_pickle=False) as t:ref=t['log_RL_LR']
        for k,a in jobs.items():
            d='results/'+k+'/'
            j=json.loads(z.read(d+'state.json'))
            a.update(manifest=json.loads(z.read(d+'done.json')),status=j['status'],indices=[])
            check(j['job']==k and j['mode']==a['mode'] and j['uid']==a['uid'],k)
        for t in index: jobs[t['job']]['indices'].append((int(t['index']),int(t['L']),int(t['R'])))
        op=sorted(rows('operand'),key=lambda a:a['first']!='left')
        op=list({(r['job'],r['L'],r['R']):r for r in reversed(op)}.values())
        forks=[r for r in rows('forks') if r['pick']==r['conflict']=='True']
        rated=[r for r in forks if r['primary']=='True']
        check([len(jobs),len(index),len(op),len(forks),len(rated)]==[2243,2279,272,1593,1068],'population')
        check(Counter(a['status'] for a in jobs.values())=={'PASS':2115,'REVIEW':128},'status counts')
        return jobs,index,ref,op,forks,rated,rows('records')

class Reader:
    def __init__(self,f):
        self.f=f;self.h=hashlib.sha256()
    def read(self,n=-1):
        b=self.f.read(n);self.h.update(b);return b

def stamp(d):
    return np.array([[s.st_size,s.st_mtime_ns,s.st_ino,s.st_ctime_ns] for s in
        ((d/n).stat() for n in ('attention.npy.gz','block.npz','state.json','done.json'))],dtype=np.int64)

def scan(a,ref):
    k=a['job'];d=B/'results'/k;p=C/(k+'.npz');h=C/(k+'.sha256')
    sig=stamp(d)
    if p.exists() and h.exists() and h.read_text()==sha(p):
        with np.load(p,allow_pickle=False) as t:
            if np.array_equal(sig,t['stamp']):return True
    man=a['manifest']
    check(man==json.loads((d/'done.json').read_bytes()),k,'manifest')
    for f in ('state.json','block.npz'):check(sha(d/f)==man[f],k,f)
    with np.load(d/'block.npz',allow_pickle=False) as b:
        w=b['weights'];m=b['mass']
    check(w.shape==(36,32,32,32) and m.shape==(36,32,32,3) and np.isfinite(w).all() and (w>=0).all(),k,'block')
    s=a['position_start'];n=min(s,a['true_prompt_length'])
    prev=max(n,s-32)
    mass=np.empty((36,32,32,4),np.float32)
    # Before the choice: mass from each candidate R to earlier occurrences of its own forecast.
    prefix=np.asarray(a['prompt_ids']+a['prefix_ids'])
    check(len(prefix)==s,k,'prefix')
    rp=sorted({r for _,_,r in a['indices']})
    hits=[np.flatnonzero(prefix[n:]==a['tokens'][a['hidden'].index(t)])+n for t in rp]
    copy=np.zeros((len(rp),36,32),np.float32)
    mx=0.
    with (d/'attention.npy.gz').open('rb') as f:
        reader=Reader(f)
        with gzip.GzipFile(fileobj=reader,mode='rb') as g:
            check(np.lib.format.read_magic(g)==(1,0),k,'magic')
            shape,order,typ=np.lib.format.read_array_header_1_0(g)
            check(shape==(36,32,32,s+32) and not order and typ==np.dtype('<u2'),k,shape)
            for i in range(36):
                # Full rows, including prompt, earlier generated prefix, previous 32 and current block.
                u=np.frombuffer(g.read(2048*(s+32)),dtype='<u2').reshape(32,32,s+32)
                check(u.max()<=0x3f80,k,'nonfinite, negative or >1')
                x=(u.astype('<u4')<<16).view('<f4')
                for j,(lo,hi) in enumerate(((0,n),(n,prev),(prev,s),(s,s+32))):
                    mass[i,:,:,j]=x[:,:,lo:hi].sum(-1)
                for j,t in enumerate(rp):
                    copy[j,i]=x[:,t,:][:,hits[j]].sum(1)
                check(np.allclose(x[:,:,s:],w[i],rtol=.0041,atol=1e-38),k,'BF16 slice',i)
                del x,u
            check(g.read(1)==b'',k,'trailing data')
        check(reader.h.hexdigest()==man['attention.npy.gz'],k,'attention sha')
    mx=float(np.max(abs(mass.sum(-1)-1)))
    err=float(np.max(abs(np.stack([mass[...,0],mass[...,1]+mass[...,2],mass[...,3]],-1)-m)))
    check(mx<.005 and err<.005,k,'mass',mx,err)
    hidden=np.array(a['hidden'])
    l,r=np.triu_indices(len(hidden),1)
    l,r=hidden[l],hidden[r]
    z=np.log((w[:,:,r,l]+1e-12)/(w[:,:,l,r]+1e-12)).transpose(2,0,1).copy()
    for ix,left,right in a['indices']:
        loc=np.flatnonzero((l==left)&(r==right))
        check(len(loc)==1 and np.allclose(z[loc[0]],ref[ix],atol=2e-6),k,'pair',ix)
    check(np.array_equal(sig,stamp(d)),k,'file changed')
    save(p,stamp=sig,z=z,l=l,r=r,mass=mass,errors=np.array([mx,err]),
         copy=copy,rp=np.array(rp),freq=np.array([len(t)/max(1,s-n) for t in hits]),
         log_rl=np.log(w[:,:,r,l]+1e-12).mean((0,1)))
    atomic(h,sha(p))
    return False

def run_scan(jobs,ref):
    start=time.monotonic();reused=0;bad=[];total=readbytes=0
    for i,(k,a) in enumerate(jobs.items(),1):
        disk()
        try:
            old=scan(a,ref);reused+=old
            b=(B/'results'/k/'attention.npy.gz').stat().st_size
            total+=b
            if not old:readbytes+=b
        except (ValueError,OSError,EOFError,KeyError,zipfile.BadZipFile) as e:
            bad.append(dict(job=k,error=str(e)));table('issues',bad)
            print('ERROR',k,e,flush=True)
            if len(bad)>=5:raise
        if i==1 or i%25==0 or i==len(jobs):
            print(time.strftime('%FT%TZ',time.gmtime()),'verified',i-len(bad),'/',len(jobs),'cache hits',reused,
                  'attention GiB %.2f | read MiB/s %.1f | free GiB %.2f'%(total/G,readbytes/2**20/max(.01,time.monotonic()-start),shutil.disk_usage(O).free/G),flush=True)
    table('issues',bad)
    check(not bad,'incomplete scan; see issues.csv')

def data(k):
    with np.load(C/(k+'.npz'),allow_pickle=False) as a:
        return [a[n] for n in ('l','r','z','mass','errors')]

def extract(jobs,index):
    # For exact geometry each other task has weight one, irrespective of how many states it supplies.
    groups=defaultdict(list)
    for k,a in jobs.items():groups[a['mode'],a['uid']].append(k)
    total=defaultdict(lambda:np.zeros((1024,36,32),np.float64))
    count=defaultdict(lambda:np.zeros(1024,np.int32))
    pool=defaultdict(list);audit=[]
    def aggregate(keys,collect):
        val=np.zeros((1024,36,32),np.float64);num=np.zeros(1024,np.int32);rl=np.zeros(1024)
        for k in keys:
            a=jobs[k]
            if not collect and a['status']!='PASS':continue
            l,r,z,m,err=data(k)
            if collect:
                audit.append(dict(job=k,uid=a['uid'],mode=a['mode'],status=a['status'],pairs=len(z),
                       max_norm_error=err[0],max_mass_error=err[1],attention_sha256=a['manifest']['attention.npy.gz']))
            if a['status']!='PASS':continue
            ix=l*32+r;val[ix]+=z;num[ix]+=1
            with np.load(C/(k+'.npz'),allow_pickle=False) as t:rl[ix]+=t['log_rl']
            if collect:
                probs=np.zeros(32);probs[a['hidden']]=a['probs']
                ys=z.mean((1,2))
                for j,g in enumerate(ix):
                    pool[a['mode'],int(g)].append((a['uid'],probs[l[j]],probs[r[j]],len(a['hidden']),math.log2(a['position_start']+32),float(ys[j])))
        return val/np.maximum(num[:,None,None],1),num>0,rl/np.maximum(num,1)
    rl_total=defaultdict(lambda:np.zeros(1024))
    for (mode,uid),keys in groups.items():
        v,mask,rl=aggregate(keys,True)
        rl_total[mode]+=rl
        total[mode]+=v;count[mode]+=mask
    table('inventory',audit)
    bygeo={}
    for key,rows in pool.items():
        uid=np.array([r[0] for r in rows]);arr=np.array([r[1:] for r in rows])
        bygeo[key]=(uid,arr)
    pool.clear()
    shape=(len(index),36,32)
    base=np.empty(shape,np.float32);res=np.empty_like(base);obs=np.empty_like(base)
    features=[None]*len(index);controls=[];geo=[]
    for mode,cnt in count.items():
        for g in np.flatnonzero(cnt):
            geo.append(dict(mode=mode,L=g//32,R=g%32,tasks=cnt[g],mean=total[mode][g].mean()/cnt[g]))
    table('geometry',geo)
    for (mode,uid),keys in groups.items():
        own,has,rl=aggregate(keys,False)
        for k in keys:
            a=jobs[k];l,r,z,m,err=data(k)
            probs=np.zeros(32);probs[a['hidden']]=a['probs']
            with np.load(C/(k+'.npz'),allow_pickle=False) as arr:
                rp,copy,freq,log_rl=[arr[key] for key in ('rp','copy','freq','log_rl')]
            geoids=32*l+r
            excess=log_rl-(rl_total[mode][geoids]-rl[geoids])/(count[mode][geoids]-has[geoids].astype(int))
            for ix,L,U in a['indices']:
                g=L*32+U;size=count[mode][g]-int(has[g]);check(size>=5,k,size)
                j=np.flatnonzero(l*32+r==g)[0]
                base[ix]=(total[mode][g]-own[g])/size
                obs[ix]=z[j];res[ix]=obs[ix]-base[ix]
                ids,arr=bygeo[mode,g]
                query=np.array([probs[L],probs[U],len(a['hidden']),math.log2(a['position_start']+32)])
                diff=(arr[:,:4]-query)/[.1,.1,4,1]
                dist=(diff*diff).sum(1)
                near=[];seen={uid}
                for t in np.argsort(dist,kind='stable'):
                    if ids[t] in seen:continue
                    seen.add(ids[t]);near.append(t)
                    if len(near)==20:break
                check(len(near)==min(20,size),'matched',ix)
                ref=float(arr[near,4].mean())
                for t in near:
                    controls.append(dict(index=ix,control_uid=ids[t],distance=math.sqrt(dist[t]),
                        pL=arr[t,0],pR=arr[t,1],masks=arr[t,2],log2_length=arr[t,3],score=arr[t,4]))
                # A within-state check requiring two other masked positions at the same distance.
                sel=(r-l==U-L)&(l!=L)&(l!=U)&(r!=L)&(r!=U)
                raw=float(obs[ix].mean())
                row=dict(index=ix,job=k,uid=uid,mode=mode,status=a['status'],L=L,R=U,distance=U-L,
                    pL=probs[L],pR=probs[U],masks=len(a['hidden']),length=a['position_start']+32,
                    ref_tasks=size,raw=raw,bias=float(base[ix].mean()),residual=float(res[ix].mean()),
                    matched=raw-ref,neighbors=len(near),match_rms=float(np.sqrt(dist[near].mean())),
                    within_n=int(sel.sum()),within=raw-float(z[sel].mean()) if sel.any() else None)
                for q,v in enumerate(np.split(res[ix],4)):row['layers_'+str(q+1)]=float(v.mean())
                for j,name in enumerate(('prompt','older','recent32','current')):
                    row[name+'_L']=float(m[:,:,L,j].mean())
                    row[name+'_R']=float(m[:,:,U,j].mean())
                right=list(rp).index(U)
                pos=np.flatnonzero((l==L)&(r==U))[0]
                other=excess[r==U]
                rest=excess[(r==U)&(l!=L)]
                row.update(weak_R=1-probs[U],rl_log=float(log_rl[pos]),rl_excess=excess[pos],
                    left_candidates=len(other),left_rank=1+int((other>excess[pos]).sum()),
                    max_left_excess=other.max(),specificity=excess[pos]-rest.mean() if len(rest) else None,
                    past_copy=float(copy[right].mean()),past_freq=freq[right],
                    copy_excess=float(copy[right].mean())-freq[right]*(row['older_R']+row['recent32_R']))
                features[ix]=row
    check(all(features),'missing features')
    save(R/'heads.npz',raw=obs,task_baseline=base,residual=res)
    table('features',features);table('matches',controls)
    print('Pair features',len(features),'including REVIEW. PASS-only reference.')
    return features,res


def group(rows,key):
    result=defaultdict(list)
    for r in rows:result[r['uid']].append(float(r[key]))
    return {k:sum(v)/len(v) for k,v in result.items()}

def estimate(y,seed):
    if not len(y):return dict(mean=None,lo=None,hi=None,p=None)
    diff=float(y.mean());ci=[None,None];p=None
    if len(y)>=5:
        rng=np.random.default_rng(seed)
        ci=np.quantile(rng.choice(y,(5000,len(y))).mean(1),[.025,.975])
        active=y[y!=0]
        if len(active)<=15:
            n=1<<len(active)
            signs=((np.arange(n)[:,None]>>np.arange(len(active)))&1)*2-1
            p=float((np.abs(signs@active)>=abs(y.sum())-1e-10).mean())
        else:
            hits=0
            for _ in range(20):
                signs=rng.integers(0,2,(1000,len(active)),dtype=np.int8)*2-1
                hits+=int((np.abs(signs@active)>=abs(y.sum())-1e-10).sum())
            p=(hits+1)/20001
    return dict(mean=diff,lo=ci[0],hi=ci[1],p=p)

def focus(op,f):
    with zipfile.ZipFile(B/'h162_summary.zip') as ar:
        cases=list(csv.DictReader(io.StringIO(ar.read('input/cases.csv').decode('utf-8-sig'))))
        blocks={str(i):(a,b) for i,a,b in map(json.loads,gzip.decompress(ar.read('input/blocks.jsonl.gz')).splitlines())}
    def written(x,p):
        return next(t[4][t[3].index(p)] for t in x if p in t[3])
    for a in op:
        r=cases[int(a['id'])]
        check(all(str(a[k])==r[k] for k in ('uid','mode','pattern','first','L','R','truth','prior')),a['id'])
        for k in ('operand','operand_end','result','visible','final_text','following','stable_operand','wait'):
            a[k]=r[k]
        a['error_before']=int(a['prior']!=a['truth'])
        a['right_first']=int(a['first']=='right')
        a['end']=int(a['R']>=24)
        if not a['right_first']:
            a['helped']=int(a['digit_gain']>0)
            a['harmed']=int(a['digit_gain']<0)
            a['persistent_harm']=int(a['written_gain']<0)
    for a in f:
        x,y=blocks[a['id']]
        a['A_R']=written(x,a['R']);a['B_R']=written(y,a['R'])
        a['A_L']=written(x,a['L']);a['B_L']=written(y,a['L'])
        a['R_written_diff']=int(a['A_R']!=a['B_R'])
        a['L_written_same']=int(a['A_L']==a['B_L'])
        a['end']=int(a['R']>=24)
        a['right_first']=int(a['first']=='right')
        check(x[0][3]==[int(a['A'])] and y[0][3]==[int(a['B'])],a['id'])
        if a['primary']=='True':
            a['left_wins']=int(int(a['left_gain'])>0)
            a['left_loses']=int(int(a['left_gain'])<0)
    edge=[a for a in op if a['end']]
    right=[a for a in edge if a['right_first'] and a['dependent']=='1']
    stable=[a for a in right if a['stable_operand']=='True']
    left=[a for a in op if not a['right_first']]
    target=[a for a in f if a['end'] and a['right_first']]
    rated=[a for a in target if a['primary']=='True']
    changed=[a for a in rated if a['R_written_diff']]
    check((len(stable),sum(a['error_before'] for a in stable))==(18,3),'stable subset')
    check(len(rated)==140 and len(changed)==35,'fork subset',len(rated),len(changed))
    table('edge_digits',edge);table('edge_stable_right',stable)
    table('edge_right_first_forks',target);table('edge_graded',rated)
    table('edge_written_changed',changed)
    rows=[];screen=[];notes=[]
    fields=['weak_R','pL','raw','residual','matched','rl_excess','max_left_excess',
            'specificity','copy_excess','past_copy','recent32_R','older_R','hiddenR']
    def auc(p,n):
        if not len(p)*len(n):return None
        b=np.sort(n)
        return float((np.searchsorted(b,p,'left')+np.searchsorted(b,p,'right')).mean()/(2*len(n)))
    def assess(name,part,label,split=False):
        for mode in ('all','Q','K'):
            for kind in (('all','Pure','Mixed') if split else ('all',)):
                z=[a for a in part if mode in ('all',a['mode']) and kind in ('all',a['kind'])]
                if not z:continue
                for field in fields:
                    v=[a for a in z if a[field]!=None]
                    pos=[a for a in v if int(a[label])];neg=[a for a in v if not int(a[label])]
                    x=group(pos,field);y=group(neg,field)
                    paired=sorted(x.keys()&y.keys())
                    A=auc([float(a[field]) for a in pos],[float(a[field]) for a in neg])
                    rows.append(dict(target=name,mode=mode,kind=kind,feature=field,n=len(v),
                                     positive=len(pos),negative=len(neg),tasks=len({a['uid'] for a in v}),
                                     positive_tasks=len(x),negative_tasks=len(y),common=len(paired),
                                     pos_mean=np.mean(list(x.values())) if x else None,
                                     neg_mean=np.mean(list(y.values())) if y else None,
                                     paired_gap=np.mean([x[u]-y[u] for u in paired]) if paired else None,
                                     auc_higher_positive=A))
                    if mode==kind=='all' and field in ('weak_R','residual','rl_excess','max_left_excess'):
                        notes.append(f'{name} {field} positives={len(pos)}/{len(v)} on {len(x)} positive tasks, AUC={A}')
    assess('premature_wrong_stable_operand',stable,'error_before')
    assess('initial_conflict_all_dependent_right',right,'error_before')
    for prefix,z in [('end', [a for a in left if a['end']]),('all',left)]:
        assess(prefix+'_repair_if_wrong',[a for a in z if a['error_before']],'helped')
        good=[a for a in z if not a['error_before']]
        assess(prefix+'_harm_if_correct',good,'harmed')
        assess(prefix+'_written_harm_if_correct',good,'persistent_harm')
        assess(prefix+'_help_vs_harm',[a for a in z if a['digit_gain']],'helped')
    assess('R_changes_next_step',target,'Lfirst_Rchanges',True)
    assess('R_changes_written',target,'R_written_diff',True)
    assess('L_better_among_different',[a for a in rated if int(a['delta'])],'left_wins',True)
    assess('L_better_written_diff',[a for a in changed if int(a['delta'])],'left_wins',True)
    for mode in ('all','Q','K'):
        for kind in ('all','Pure','Mixed'):
            for name,q in [('right_first',rated),('different_R',changed),
                           ('different_R_same_L',[a for a in changed if a['L_written_same']]),
                           ('strict',[a for a in rated if a['strict']=='True'])]:
                sub=[a for a in q if mode in ('all',a['mode']) and kind in ('all',a['kind'])]
                if not sub:continue
                for field in ('always_L','raw','residual','matched','rl_excess','top_L'):
                    picks=[a for a in sub if field=='always_L' or
                         (a['left_rank']==1 and a['rl_excess']>0 if field=='top_L' else a[field]>0)]
                    screen.append(dict(sample=name,mode=mode,kind=kind,field=field,n=len(sub),flagged=len(picks),
                          tasks=len({a['uid'] for a in sub}),wins=sum(a['left_wins'] for a in picks),
                          losses=sum(a['left_loses'] for a in picks)))
    table('edge_screen',screen);table('edge_scores',rows)
    notes[:0]=['H163 focus | End = R index 24-31; L<R masked before choice.',
        'Arithmetic causal evidence limited: 3 wrong on 2 tasks out of 18 stable-operand, right-first dependent cases.',
        'AUC is descriptive, higher score predicts named target. No tuning. See methods.txt.',
        'Graded forks with native right first. Alternative = left first. Not all are logical consequences.']+[
        '{sample} {field} n={n} flagged={flagged} fix={wins} regression={losses}'.format(**a)
        for a in screen if a['mode']==a['kind']=='all' and a['sample'] in ('right_first','different_R')]
    atomic(R/'edge_report.txt','\n'.join(notes)+'\n')
    print('\n'.join(notes[:16]))


def compare(op,forks,rated,records,features,heads):
    def join(r):
        t=features[int(r['index'])]
        check(t['job']==r['job'] and t['L']==int(r['L']) and t['R']==int(r['R']),r['index'])
        return dict(r,**t)
    table('records_all',[join(a) for a in records])
    op=[join(a) for a in op]
    left=[a for a in op if a['first']=='left']
    for a in left:
        a['digit_gain']=int(a['fix'])
        a['written_gain']=int(a['written']==a['truth'])-int(a['prior']==a['truth'])
        check(a['digit_gain']==int(a['post']==a['truth'])-int(a['prior']==a['truth']),'digit')
    check(len(left)==188 and Counter(a['digit_gain'] for a in left)=={1:81,-1:3,0:104},'digit baseline')
    table('operands',op)
    f=[join(a) for a in forks]
    s=[a for a in f if a['primary']=='True']
    check(len(s)==len(rated) and Counter(int(a['delta']) for a in s)=={1:79,-1:78,0:911},'outcome baseline')
    scores=('raw','residual','matched','within')
    for a in f:
        ori=1 if int(a['B'])==a['L'] else -1
        check({int(a['A']),int(a['B'])}=={a['L'],a['R']},'positions')
        a['orientation']=ori
        for key in scores:
            if a[key] is None:continue
            a[key+'_aligned']=ori*a[key]
            a[key+'_sensitivity']=np.sign(a[key])*int(a['sensitivity'])
            if a['primary']=='True':
                a[key+'_choose_B']=int(ori*a[key]>0)
                a[key+'_gain']=int(a['delta'])*a[key+'_choose_B']
    check(Counter(a['raw_gain'] for a in s)=={1:33,-1:38,0:997},'raw policy')
    focus(op,f)
    table('forks',f);table('graded',s)
    table('fixes_regressions',[a for a in s if int(a['delta'])])
    table('digit_changes',[a for a in left if a['digit_gain']])
    out=[];pol=[];bytask=[];diag=[];byhead=[]
    def test(family,name,mode,kind,values,n,plus='',minus=''):
        v=np.array(list(values.values()),float)
        label='|'.join((family,name,mode,kind))
        seed=int(hashlib.sha256(label.encode()).hexdigest()[:8],16)
        out.append(dict(family=family,test=name,mode=mode,kind=kind,n=n,tasks=len(v),
             positive_rows=plus,negative_rows=minus,**estimate(v,seed),holm=None))
        bytask.extend(dict(label=label,uid=u,value=t) for u,t in values.items())
    def summary(name,mode,kind,rows,key,contrast,aligned=False):
        a=[r for r in rows if float(r[contrast])>0 and r.get(key)!=None]
        b=[r for r in rows if float(r[contrast])<0 and r.get(key)!=None]
        x=group(a,key);y=group(b,key)
        common=sorted(x.keys()&y.keys())
        def avg(z):return float(np.mean(list(z.values()))) if z else None
        diag.append(dict(sample=name,mode=mode,kind=kind,feature=key,n_positive=len(a),n_negative=len(b),
            positive_tasks=len(x),negative_tasks=len(y),positive_mean=avg(x),negative_mean=avg(y),
            common_tasks=len(common),matched_positive=avg({u:x[u] for u in common}),matched_negative=avg({u:y[u] for u in common})))
        fam='primary' if name in ('digit','answer') and mode==kind=='all' and key in ('residual','residual_aligned') else 'subgroups'
        test(fam,name+'_fix_minus_loss_'+key,mode,kind,{u:x[u]-y[u] for u in common},len(a)+len(b),len(a),len(b))
        if key in ('residual','residual_aligned') and a and b:
            def meanheads(rows):
                by=defaultdict(list)
                for r in rows:by[r['uid']].append(heads[r['index']]*(r['orientation'] if aligned else 1))
                return {u:np.mean(z,axis=0) for u,z in by.items()}
            xh,yh=meanheads(a),meanheads(b)
            pa=np.mean(list(xh.values()),0);pb=np.mean(list(yh.values()),0)
            gap=np.mean([xh[u]-yh[u] for u in common],0) if common else np.full_like(pa,np.nan)
            for i,j in np.ndindex(pa.shape):
                byhead.append(dict(sample=name,mode=mode,kind=kind,layer0=i,head0=j,fix=pa[i,j],loss=pb[i,j],
                    paired_gap=gap[i,j] if common else None,tasks=len(common)))
    for mode in ('all','Q','K'):
        def select(rows,kind='all'):
            return [a for a in rows if mode in ('all',a['mode']) and kind in ('all',a['kind'])]
        for label,rows in [('digit',left),('written',left),('omit109',[a for a in left if a['uid']!='omni/109'])]:
            v=select(rows)
            for key in scores:
                summary(label,mode,'all',v,key,'written_gain' if label=='written' else 'digit_gain')
        for key in scores:
            v=[a for a in select(op) if a[key]!=None]
            x=group([a for a in v if a['dependent']=='1'],key)
            y=group([a for a in v if a['dependent']=='0'],key)
            test('diagnostic','dependent_minus_independent_'+key,mode,'all',{u:x[u]-y[u] for u in sorted(x.keys()&y.keys())},len(v))
        for kind in ('all','Pure','Mixed'):
            v=select(s,kind)
            for key in scores:
                k=key+'_aligned'
                summary('answer',mode,kind,v,k,'delta',True)
                q=[a for a in v if a.get(k)!=None]
                gain=key+'_gain'
                wins=sum(a[gain]>0 for a in q);loss=sum(a[gain]<0 for a in q)
                pol.append(dict(mode=mode,kind=kind,score=key,n=len(q),tasks=len({a['uid'] for a in q}),
                    left=sum(a[key]>0 for a in q),choose_B=sum(a[key+'_choose_B'] for a in q),wins=wins,losses=loss,
                    net=wins-loss,bf_wins=sum(int(a['delta'])>0 for a in q),bf_losses=sum(int(a['delta'])<0 for a in q)))
                test('primary' if key=='residual' and mode==kind=='all' else 'policy',
                     'policy_vs_K4V4_'+key,mode,kind,group(q,gain),len(q),wins,loss)
                if key!='raw':
                    for r in q:r['vs_raw']=r[gain]-r['raw_gain']
                    test('policy','policy_vs_raw_'+key,mode,kind,group(q,'vs_raw'),len(q))
                sub=[a for a in select(f,kind) if int(a['sensitivity']) and a[key]!=None]
                test('direction','one_sided_'+key,mode,kind,group(sub,key+'_sensitivity'),len(sub))
            for flag in ('strict','no_follow'):
                part=[a for a in v if a[flag]=='True']
                test('policy',flag+'_policy',mode,kind,group(part,'residual_gain'),len(part),
                     sum(a['residual_gain']>0 for a in part),sum(a['residual_gain']<0 for a in part))
    for family in set(a['family'] for a in out):
        rows=[a for a in out if a['family']==family]
        best=0
        for i,a in enumerate(sorted((r for r in rows if r['p']!=None),key=lambda r:r['p'])):
            best=max(best,min(1,a['p']*(len(rows)-i)));a['holm']=best
    table('tests',out);table('per_task',bytask);table('effects',diag)
    table('head_contrasts_descriptive',byhead);table('policies',pol)
    balance=[]
    for mode in ('Q','K'):
        for family,v in [('operand',op),('conflict',f),('graded',s)]:
            for dist in [0,*range(1,32)]:
                q=[a for a in v if a['mode']==mode and dist in (0,a['distance'])]
                if not q:continue
                for key in scores:
                    w=[a for a in q if a[key]!=None]
                    if not w:continue
                    balance.append(dict(mode=mode,family=family,distance=dist or 'all',score=key,n=len(w),
                        task_mean=np.mean(list(group(w,key).values())),positive_fraction=np.mean([a[key]>0 for a in w])))
    table('balance',balance)
    lines=['H163 CPU | All 2243 H162 states read and verified | PASS 2115, REVIEW 128 excluded from inference.',
      'Q = QuMix, K = dLLM-KVQ. Corrected scores use other tasks only. Positive recommends left first.',
      'Local digit next prediction: 188, +81/-3. Graded forks: 1068, BF-position branch +79/-78.',
      'Head effects descriptive only. No causal inference. No new generations.',
      'Policies vs K4/V4, per fork. Same-distance within controls have incomplete coverage.']
    for a in pol:
        if a['kind']=='all' or a['score']=='residual':
            lines.append('{mode} {kind} {score} n={n} left={left} choseB={choose_B} +{wins} -{losses} net={net}'.format(**a))
    lines+=['Task-weighted tests. Fix-minus-loss uses ONLY tasks containing both. None = insufficient data.']
    for a in out:
        if a['family']=='primary' or (a['mode']==a['kind']=='all' and ('residual' in a['test'] or 'matched' in a['test'])):
            lines.append('{test} tasks={tasks} mean={mean} CI=[{lo},{hi}] Holm={holm}'.format(**a))
    for d in diag:
        if d['mode']==d['kind']=='all' and d['sample'] in ('digit','answer') and d['feature'].startswith('residual'):
            lines.append('{sample}: fix mean={positive_mean} on {positive_tasks} tasks, loss mean={negative_mean} on {negative_tasks} tasks, paired tasks={common_tasks}'.format(**d))
    lines+=['No measured advantage should be inferred from sparse comparisons. See methods.txt.']
    atomic(R/'report.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines))


METHODS="""H163 Offline. Exploratory analysis of one frozen H162 snapshot.
Focus: edge_report.txt, edge_scores.csv, edge_screen.csv and individual edge_* CSVs.
R in 24..31, L masked somewhere to its left. Arithmetic dependence uses possible variants
of a proposed operand under a visible output prefix. Stable operand is a post-hoc check.
Its truth concerns an arithmetic digit, not the solution. Wrong forecasts conditional on L
are separated from harm to a correct forecast. A later write can differ from the next step.
For alternative branches A=native R first, B=L first in the edge_right_first set.
These are positional candidates, not validated semantic dependencies. Different_R and same_L
compare actual written IDs at these positions and are retrospective slices only. Later edits
are possible. Screening is relative to A, with B chosen only when the rule fires.
weak_R = 1-pR. rl_excess = mean log attention R to L minus same-geometry other-task mean;
max_left_excess scans ALL currently hidden positions to the left without knowing which is L.
top_L checks whether the proposed alternative is rank one and has positive excess.
specificity subtracts the mean excess of other masked positions left of R (NA if none).
past_copy is mean R attention to occurrences of its current forecast token in the generated
prefix. copy_excess subtracts its frequency times generated history attention. Not semantic proof.
The edge analyses are exploratory. AUC uses raw scores as specified, positive class as named,
no sign optimization, no trained model. Do not select a winning head or rule using these labels.
Every compressed stream is checked against the pinned H162 manifest, including all columns and all heads.
All attention row sums and four-region masses are recomputed from BF16. The last 32 columns
are checked against FP32 and FP32 is used for log ratios. Exact H162 pair scores are cross-checked.
recent32 is the last up-to-32 generated tokens before this block. 'older' excludes the prompt.
Every measured candidate is in features.csv, including REVIEW for inspection. records_all.csv maps
the original rows. REVIEW never supplies controls or outcome data. No fitting on outcome labels.

Score = log((attention[R,L]+1e-12)/(attention[L,R]+1e-12)), averaged over 36 x 32.
Positive suggests L first. For each head and layer, residual subtracts the PASS mean for exactly
the same quantizer and (L,R) with both positions masked, all other uid only. Mean within each
other uid, then across uid. No shared uid. This removes the reference mean, not all positional bias.
Controls are ordinary masked pairs, not guaranteed semantically independent. Check balance.csv.
Matched sensitivity = raw minus mean of up to 20 nearest other uid (one state per uid),
same mode and positions. Euclidean scales for pL,pR,masks,log2(context length) = 0.1,0.1,4,1.
Matches and distances are saved. Within = raw minus mean across disjoint masked pairs with
same distance in this state. Missing matches are excluded, coverage shown. No extrapolation.
heads.npz uses index in features.csv and zero-based layer,head. Per-head contrasts descriptive.

Digit = actual operand first, next forecast conditional on proposed operand. Written = later write.
Most arithmetic rows have no Pure/Mixed label. Predictions are not correctness of whole solution.
Answer = primary graded conflict representative. Delta compares B (BF-position branch) against A
(native). Aligned score = score if B is left, else negated; >0 selects B, tie keeps A. Gains and
losses count forks, not independent tasks. Later interventions may differ; strict and no_follow
are additional slices. primary policy evaluates all 1068, including 911 unchanged outcomes.
Positive/negative group means in effects.csv include all such tasks; statistical contrasts
use only common uid with both signs. Outcome gain tests instead use all covered tasks.
One-sided sensitivity uses signed concordance (+1 match, -1 mismatch, 0 tie).
Task-weighted means, unadjusted percentile bootstrap CI (5000, resample uid), two-sided task
sign flips (exact through 15 nonzero tasks otherwise 20000 draws with add-one correction).
No inference below five tasks. Holm within family, including untestable slots in denominator.
Primary family: paired digit and answer residual differences and residual policy vs native.
All other tests exploratory. Sparse local regressions limit inference. No causal claims.
Cache in the run directory is restart data only. Compressed summary holds tables, per-head
candidate arrays, manifest, and source. H162 remains read-only. Same script and unchanged
source files by size/mtime/ctime/inode allow validated cache reuse. No raw matrix copies.
"""
def main():
    check(S.name=='h163.py' and O!=B and __debug__,'run h163.py with assertions enabled')
    for d in (C,R):d.mkdir(exist_ok=True)
    disk()
    print('H163 CPU',sys.version,platform.platform(),np.__version__,time.strftime('%FT%TZ',time.gmtime()),'source',B)
    jobs,index,ref,op,forks,rated,records=src()
    print('Verified H162 snapshot, jobs',len(jobs),'candidates',len(index),'source SHA',EXPECTED)
    run_scan(jobs,ref)
    disk()
    print('Estimating held-out geometric references')
    features,heads=extract(jobs,index)
    compare(op,forks,rated,records,features,heads)
    atomic(R/'methods.txt',METHODS)
    atomic(R/'run.json',json.dumps(dict(source=str(B),h162=EXPECTED,script=sha(S),numpy=np.__version__,
        python=sys.version,utc=time.strftime('%FT%TZ',time.gmtime()),states=len(jobs),pairs=len(features)),indent=2))
    disk()
    files=[S]+[p for p in sorted(R.iterdir()) if p.is_file() and not p.name.endswith('.part')]
    manifest=O/'SHA256.txt'
    atomic(manifest,''.join(sha(p)+'  '+p.name+'\n' for p in files))
    tmp=O/'h163_summary.zip.part';dst=O/'h163_summary.zip'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in files+[manifest]:z.write(p,p.name)
    with zipfile.ZipFile(tmp) as z:
        check(z.testzip() is None,'zip crc')
        for s in z.read('SHA256.txt').decode().splitlines():
            check(hashlib.sha256(z.read(s[66:])).hexdigest()==s[:64],s)
    tmp.replace(dst);digest=sha(dst)
    atomic(O/'h163_summary.zip.sha256',digest+'  '+dst.name+'\n')
    atomic(O/'FINISHED',digest+'\n')
    print('ZIP OK',dst,'SHA256',digest,flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        atomic(O/'failure.txt',traceback.format_exc());raise

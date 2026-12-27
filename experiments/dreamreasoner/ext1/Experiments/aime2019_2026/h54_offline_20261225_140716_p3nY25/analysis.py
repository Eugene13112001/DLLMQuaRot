import os,re,sys,math,io,csv,gzip,zipfile,hashlib,json,traceback,time,platform
from pathlib import Path
from collections import Counter
import numpy as np
B=Path.cwd();O=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
T=Path('/tmp')/f'evgeniystep-dream-{os.getuid()}-v1'
if T.exists():assert T.stat().st_uid==os.getuid() and not T.is_symlink() and not (T.stat().st_mode&0o077)
sha=lambda b:hashlib.sha256(b).hexdigest()
def digest(f):
 with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def save(n,r):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for t in r for k in t)) or ['id']);w.writeheader();w.writerows(r)
def enc(x):return json.dumps(x,ensure_ascii=True,allow_nan=False)
def parse(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def trace(f):return f.with_suffix('.jsonl.gz')
def path(f):
 f=Path(f)
 if not f.is_absolute():f=B/f
 if f.is_file():return f
 if f.is_relative_to(T):return B/f.relative_to(T)
 if f.is_relative_to(B):return T/f.relative_to(B)
 return f
def root(n):return T/n if (T/n/'protocol.json').is_file() else B/n
def exact(w,l):
 n=w+l;return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
source=B/'h51_offline_20261225_132858_a6pjjh'
archive=source.with_suffix('.zip')
if archive.exists():
 z=zipfile.ZipFile(archive);manifest=z.read('SHA256.txt')
else:
 manifest=(source/'SHA256.txt').read_bytes();z=None
sums={n:h for h,n in (s.split('  ',1) for s in manifest.decode().splitlines())}
def get(n):
 b=z.read(n) if z else (source/n).read_bytes()
 assert sha(b)==sums[n],n
 (O/('h51_'+n)).write_bytes(b);return parse(b)
def key(r):return r['ds'],r['id']
keep={'aime83','new181','pilot20','math500','lcb175'}
matched=get('matched.csv')
suite=[r for r in matched if r['endpoint']=='rewind' and r['group'] in keep]
for r in suite:
 for k in ('q0','q1','k0','k1'):r[k]=int(r[k]);assert r[k] in (0,1)
 r.update(discord=int(r['q0']!=r['k0']),discord_after=int(r['q1']!=r['k1']))
selected=[r for r in suite if r['discord']]
assert len(suite)==len(set(map(key,suite)))==710 and len(selected)==77
assert [sum(r[k] for r in selected) for k in ('q0','k0','q1','k1')]==[27,50,52,51]
save('selected77',selected);save('suite710',suite)
branches={(r['ds'],r['id'],r['mode'],r['arm']):r for r in get('branches.csv')}
old={r['key']:r for r in get('native.csv')}
bf={key(r):r for r in get('bf16.csv')}

raw=z.read('math_plan.json') if z else (source/'math_plan.json').read_bytes()
assert sha(raw)==sums['math_plan.json']
mathid={r['id']:int(r['index']) for r in json.loads(raw)}
P=B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1'
L=root('dream_h23_lcb_v6_175_k4v4_24576_v1')
U=root('dream_h45_omni201_k4v4_h17_h34d_24576_v1')
R=B/'dream_h37_native_rewind_24576_v2'
Q,K='qumix_k4v4','dllm_kvq_k4v4'
def unpack(x):
 for k in ('row','metrics','generation','result','record','output'):
    if isinstance(x.get(k),dict):x={**x[k],**x}
 return next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if isinstance(x.get(k),list)),None)
def readbase(r,m,arm):
 ds,i=key(r);v=branches[ds,i,m,arm]
 assert v['input_sha']
 f=path(v['input']);raw=f.read_bytes();assert sha(raw)==v['input_sha'],f
 x=json.loads(raw);t=unpack(x);assert t
 blob=trace(f).read_bytes() if v['trace_sha'] else None
 if blob:assert sha(blob)==v['trace_sha']
 if arm=='native' and ds=='aime':x,t=extend(old[v['case']],x,t)
 return dict(x=x,t=t,blob=blob,file=str(f),raw=sha(raw),v=v)
def extend(v,x,t):
 if v['extension']:
    b=path(v['extension']).read_bytes();assert sha(b)==v['extension_sha']
    x=json.loads(b);u=x['token_ids'];assert u[:len(t)]==t;t=u
 return x,t
def readbf(r):
 ds,i=key(r);v=bf[ds,i]
 if v['origin'] in ('missing','legacy_unverified','review'):return None
 if ds in ('aime','omni'):
    u=old[f'{ds}_{i}_bf16'];f=path(u['file']);expected=u['json_sha']
 else:
    f=path({'omni201':U/'results'/(i+'_bf16_base.json'),'lcb':L/(i+'_bf16.json'),'math':P/('%03d_bf16.json'%mathid.get(i,-1))}[ds])
    expected=v['sha']
 if not expected:return None
 raw=f.read_bytes();assert sha(raw)==expected
 x=json.loads(raw);t=unpack(x)
 if not t:return None
 if ds=='aime':x,t=extend(u,x,t)
 if ds=='math' and len(t)>=16384:return None
 g=trace(f);h=x.get('trace_sha',x.get('trace_sha256')) if ds not in ('aime','omni') else v['sha']
 blob=g.read_bytes() if g.is_file() and h else None
 if blob:assert sha(blob)==h
 return dict(x=x,t=t,blob=blob,file=str(f),raw=sha(raw))



from collections import defaultdict
A=B/'h53_offline_20261225_135932_RNSgeH.zip'
expected='9b32cc64e3a16546f490e8648f1308d3402be30fc2e671661d11e682668abd55'
assert digest(A)==expected,'H53 digest mismatch'
with zipfile.ZipFile(A) as ar:
 assert ar.read('h51_SHA256.txt')==manifest
 data=ar.read('pairs.csv');(O/'h53_pairs.csv').write_bytes(data)
 sims={(x['ds'],x['id'],x['endpoint']):x for x in parse(data)}
(O/'h51_SHA256.txt').write_bytes(manifest)
(O/'h51_math_plan.json').write_bytes(raw)
per=get('per_id.csv')
blob=z.read('checks.jsonl.gz') if z else (source/'checks.jsonl.gz').read_bytes()
assert sha(blob)==sums['checks.jsonl.gz']
(O/'h51_checks.jsonl.gz').write_bytes(blob)
first={};counts=Counter()
for line in gzip.GzipFile(fileobj=io.BytesIO(blob)):
 e=json.loads(line);k=e['key'];counts[k]+=1
 if e['swap'] and k not in first:first[k]=e
bench={'aime':'AIME','math':'MATH','lcb':'LCB','omni':'Omni','omni201':'Omni'}
modes={Q:'Q',K:'K'}
F=['log_block','step','hidden','top','gap','margin','distance','prior_checks']
design=dict(seed=54001,h53=expected,h51=sha(manifest),numpy=np.__version__,python=platform.python_version(),scope='All H51 per_id rows inventoried. Primary groups as H53. No live refresh, no new grades. Unknown outcomes omitted.',primary='Plain accuracy difference in gains (Q H17-Q native)-(K H17-K native), long BF >=4096 vs short, within-benchmark overlap weighted. Rewind secondary. Paired stratified bootstrap by ID within benchmark and length. Exploratory, nominal intervals.',timing='Recorded pass, one based. First different set of committed positions or committed tokens against native BF. Same-state only until split. Censor missing order. Baseline text Dice is retrospective only.',model='Leave one benchmark out, pooled standardized ridge penalty 10 with intercept, select H17 if predicted gain >0 at first accepted edit, else native. Features at decision, no final lengths, grades, BF, benchmark or quantizer as predictors. Evaluate plain and D separately. No edit -> native. Offline simulation only, unverified prefixes flagged.',features=F)
(O/'design.json').write_text(enc(design))
print('H54 frozen H51 rows',len(per),'first edits',len(first),'H53 scores',len(sims))
def walk(a):
 with gzip.GzipFile(fileobj=io.BytesIO(a['blob'])) as fh:
    for n,line in enumerate(fh,1):
        x=json.loads(line)
        if isinstance(x,list):b,step,q,_,ch,h,u=x[:7]
        else:b,step,q,ch,h,u=[x[k] for k in ('block','step','q','chosen','hidden','tokens')]
        pos=tuple(sorted(ch));tokens=tuple(u[h.index(p)] for p in pos)
        yield n,b,tuple(sorted(h)),pos,tokens,tuple(sorted(q))
def split(a,b):
 if not a or not b or not a['blob'] or not b['blob']:return None,'missing',0
 n=0
 for u,v in zip(walk(a),walk(b)):
    n=u[0]
    if u[1:3]!=v[1:3]:return None,'mask_mismatch',n
    if u[3]!=v[3]:return n,'position',n
    if u[4]!=v[4]:return n,'token',n
 return None,'end_or_censored',n
def checkprefix(c,h,e):
 if not c or not h or not c['blob'] or not h['blob']:return 'missing'
 for a,b in zip(walk(c),walk(h)):
    if a[1:3]!=b[1:3]:return 'drift'
    if e and a[0]==e['pass_id']:
        return 'verified' if a[3]==b[5] and a[3]!=b[3] and b[1]==e['block'] and b[1]+b[3][0]==e['new'] else 'drift'
    if a[3:5]!=b[3:5]:return 'drift'
 return 'truncated' if e else 'no_edit'
def median(t):return float(np.median(t)) if t else None
errors=[];inventory=[];rows=[];feat={};cache={}
def issue(tag):errors.append(dict(case=k,stage=tag,detail=traceback.format_exc()))
with (O/'checkpoint.jsonl').open('w') as stream:
 for num,r in enumerate(sorted(per,key=key),1):
    ds,i=idx=key(r);m=r['mode'];k=r['key'];p=modes[m];e=first.get(k)
    j=bf.get(idx,{})
    bl=int(j['length']) if j.get('length') and j['origin'] not in ('legacy_unverified','review','missing') else None
    t=dict(case=k,ds=ds,id=i,group=r['group'],dataset=bench[ds],mode=p,bf_len=bl,long=int(bl>=4096) if bl else None,bf_correct=j.get('correct'),edit=e['pass_id'] if e else None,edit_block=e['block'] if e else None,checks=counts[k])
    if e:
        feat[k]=[math.log1p(max(0,e['block'])),e['step'],e['hidden'],e['top'],e['gap'],e['margin'],e['distance'],0]
        t.update(dict(zip(F[:-1],feat[k][:-1])))
    if idx not in cache:
        cache.clear()
        try:cache[idx]=readbf(r) if j else None
        except Exception:issue('BF');cache[idx]=None
    b=cache[idx];obj={}
    for arm in ('native','h17'):
        v=branches[ds,i,m,arm];t[arm+'_input']=v.get('input')
        if not v.get('input_sha'):continue
        try:obj[arm]=readbase(r,m,arm)
        except Exception:issue(arm)
    c,h=obj.get('native'),obj.get('h17')
    try:
        for label,a in [('base',c),('treated',h)]:
            n,reason,last=split(a,b)
            t.update({label+'_split':n,label+'_reason':reason,label+'_observed':last})
        t['prefix']=checkprefix(c,h,e)
        if e and t['base_split']:t['delay']=e['pass_id']-t['base_split']
    except Exception:issue('timing')
    inventory.append(t);stream.write(enc(t)+'\n')
    if r['group'] in keep:
        for ep,s in [('plain',''),('rewind','D')]:
            a,y=r['native'+s],r['h17'+s]
            if a not in ('0','1') or y not in ('0','1'):continue
            u=dict(t,endpoint=ep,before=int(a),after=int(y),gain=int(y)-int(a))
            sim=sims.get((ds,i,ep))
            if sim:u.update(dice=float(sim['full'+p+'0']),dice_delta=float(sim['full'+p]))
            rows.append(u)
    if num%50==0 or num==len(per):stream.flush();print('Scanned',num,'/',len(per),'read issues',len(errors))
save('inventory',inventory);save('errors',errors)
for err in errors[:2]:print(err)
prior=Counter()
for line in gzip.GzipFile(fileobj=io.BytesIO(blob)):
 e=json.loads(line);k=e['key']
 if k in first and e['pass_id']<first[k]['pass_id']:prior[k]+=1
for k in feat:feat[k][-1]=math.log1p(prior[k])
for x in inventory+rows:
 if x['case'] in feat:x['log_prior_checks']=feat[x['case']][-1]
save('features',[dict(case=k,**dict(zip(F,v))) for k,v in feat.items()])
save('per_endpoint',rows)
for p in 'QK':
 a=[x for x in inventory if x['mode']==p]
 g=[x['delay'] for x in a if 'delay' in x]
 print(p,'inventory',len(a),'prefix',dict(Counter(x.get('prefix') for x in a)),'BF split types',dict(Counter(x.get('base_reason') for x in a)))
 print(p,'edit before/at/after native BF split',sum(x<0 for x in g),g.count(0),sum(x>0 for x in g),'median signed delay',median(g))


rng=np.random.default_rng(54001)
def mean(g,f):return float(np.mean([x[f] for x in g])) if g else None
def summarize(g):
 w=sum(x['gain']==1 for x in g);l=sum(x['gain']==-1 for x in g)
 return dict(n=len(g),fixed=w,spoiled=l,delta_pp=100*(w-l)/len(g),p_exact=exact(w,l))
def groups(v):
 yield 'ALL',v
 for b in sorted(set(x['dataset'] for x in v)):yield b,[x for x in v if x['dataset']==b]
stats=[];inter=[];effects=[];routing=[];models=[];preds=[]
for ep in ('plain','rewind'):
 v=[x for x in rows if x['endpoint']==ep]
 index={(x['ds'],x['id'],x['mode']):x for x in v}
 pairs=[]
 for x in v:
    if x['mode']!='Q':continue
    y=index.get((*key(x),'K'))
    if y is None:continue
    pairs.append(dict(ds=x['ds'],id=x['id'],dataset=x['dataset'],endpoint=ep,long=x['long'],bf_len=x['bf_len'],Q=x['gain'],K=y['gain'],interaction=x['gain']-y['gain']))
 print(ep,'paired',len(pairs))
 assert len(pairs)==(755 if ep=='plain' else 710)
 effects+=pairs
 for name,g in groups(pairs):
    for col in ('Q','K','interaction'):
        boots=np.zeros(20000);total=est=0;counts={}
        for label,s in groups(g):
            if label=='ALL':continue
            a,b=[np.array([x[col] for x in s if x['long']==flag]) for flag in (0,1)]
            counts[label]=[len(a),len(b)]
            if not len(a) or not len(b):continue
            weight=len(a)*len(b)/(len(a)+len(b));total+=weight
            est+=weight*(b.mean()-a.mean())
            for start in range(0,len(boots),500):
                boots[start:start+500]+=weight*(rng.choice(b,(500,len(b))).mean(1)-rng.choice(a,(500,len(a))).mean(1))
        if total:
            lo,hi=np.percentile(100*boots/total,[2.5,97.5])
            out=dict(endpoint=ep,subset=name,target=col,long_minus_short_pp=100*est/total,lo=lo,hi=hi,n_by_group=enc(counts))
            inter.append(out)
            if name=='ALL':print(ep,col,'within benchmark long-short pp %.3f CI [%.3f,%.3f]'%(100*est/total,lo,hi),counts)
 for p in 'QK':
    u=[x for x in v if x['mode']==p]
    for name,g in groups(u):
        for label,sub in [('all',g),('short',[x for x in g if x['long']==0]),('long',[x for x in g if x['long']==1]),('paired',[x for x in g if (*key(x),'K' if p=='Q' else 'Q') in index])]:
            if sub:
                s=dict(endpoint=ep,dataset=name,mode=p,subset=label,**summarize(sub));stats.append(s)
                if name=='ALL':print(ep,p,label,len(sub),'fixed/spoiled',s['fixed'],s['spoiled'],'pp %.3f'%s['delta_pp'])
        for a,b in [(0,1),(1,0),(0,0),(1,1)]:
            sub=[x for x in g if (x['before'],x['after'])==(a,b)]
            if not sub:continue
            t=dict(endpoint=ep,dataset=name,mode=p,subset=str(a)+str(b),n=len(sub))
            for f in ('dice','dice_delta','base_split','delay','edit_block'):
                vals=[x[f] for x in sub if x.get(f)!=None]
                t[f+'_n']=len(vals);t[f+'_median']=median(vals);t[f+'_mean']=float(np.mean(vals)) if vals else None
            stats.append(t)
            if name=='ALL' and a!=b:print(ep,p,a,'->',b,'n',len(sub),'initial Dice',t['dice_mean'],'median split',t['base_split_median'],'delay',t['delay_median'])
 # All predictors are known by the first proposed accepted edit, no outcome-based input.
 for held in sorted(set(x['dataset'] for x in v)):
    train=[x for x in v if x['dataset']!=held and x['case'] in feat]
    if len(train)<10:continue
    X=np.array([feat[x['case']] for x in train],float);y=np.array([x['gain'] for x in train])
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
    X=(X-mu)/sd
    beta=np.linalg.solve(X.T@X+10*np.eye(len(F)),X.T@(y-y.mean()))
    models.append(dict(endpoint=ep,held=held,n=len(train),bias=float(y.mean()),mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist()))
    for x in v:
        if x['dataset']!=held:continue
        f=feat.get(x['case']);pred=float(y.mean()+(np.array(f)-mu)@beta) if f else None
        use=int(pred is not None and pred>0)
        preds.append(dict(x,predicted=pred,use=use,routed=x['after'] if use else x['before']))
 for p in 'QK':
    g=[x for x in preds if x['endpoint']==ep and x['mode']==p]
    for name,sub in groups(g):
        for label,a in [('all',sub),('verified_edit',[x for x in sub if x.get('prefix')=='verified'])]:
            if not a:continue
            o=dict(endpoint=ep,mode=p,dataset=name,subset=label,n=len(a),on=sum(x['use'] for x in a),native=sum(x['before'] for x in a),treated=sum(x['after'] for x in a),routed=sum(x['routed'] for x in a))
            for col in ['before','after']:
                w=sum(x['routed']>x[col] for x in a);l=sum(x['routed']<x[col] for x in a)
                o[col+'_wins']=w;o[col+'_losses']=l;o[col+'_p']=exact(w,l)
            routing.append(o)
            if name=='ALL':print('LOBO',ep,p,label,len(a),'native/H17/routed',o['native'],o['treated'],o['routed'],'on',o['on'])
for name,a in [('summary',stats),('paired_gains',effects),('interactions',inter),('predictions',preds),('routing',routing)]:save(name,a)
(O/'models.json').write_text(enc(models))
# Retrospective only: residualize within benchmark and initial correctness.
assoc=[]
for ep in ('plain','rewind'):
 for p in 'QK':
    for start in ('all',0,1):
        a=[x for x in rows if x['endpoint']==ep and x['mode']==p and 'dice' in x and (start=='all' or x['before']==start)]
        cells=defaultdict(list)
        for x in a:cells[x['dataset'],x['before']].append(x)
        zs=[]
        for cell in cells.values():
            if len(cell)<2:continue
            u=np.array([[1-x['dice'],x['gain']] for x in cell])
            zs.extend(u-u.mean(0))
        if not zs:continue
        X,Y=np.array(zs).T;den=X@X
        if den<1e-10:continue
        slope=X@Y/den
        se=np.sqrt(((X*(Y-X*slope))**2).sum())/den
        ans=dict(endpoint=ep,mode=p,baseline=start,n=len(zs),gain_pp_per_01_distance=10*slope,lo=10*(slope-1.96*se),hi=10*(slope+1.96*se))
        assoc.append(ans);print('Retrospective Dice distance HC0',ans)
save('distance_assoc',assoc)
print('Exploratory. CIs nominal, repeated looks. Unavailable split times omitted. No code execution of candidates. LOBO simulated at first edit, not a local causal effect.')
print('PARTIAL_REVIEW' if errors else 'COMPLETE','errors',len(errors),'see inventory.csv for coverage')



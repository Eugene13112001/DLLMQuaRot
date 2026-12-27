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

from collections import defaultdict
from itertools import zip_longest
A=B/'h57_offline_20261225_184343_6Fb9LG.zip'
expected='520d8f586cf51fc5395a0675fddd0d9b256a9ef702f945eb01cc5de2727baa62'
assert digest(A)==expected,'H57 checksum mismatch'
Z=zipfile.ZipFile(A)
assert Z.testzip() is None
print('H57 ZIP verified',expected)
def get(n):
 b=Z.read(n);(O/n).write_bytes(b);return parse(b)
def key(x):return x['ds'],x['id']
per=get('per_id.csv')
br={(x['case'],x['arm']):x for x in get('branches.csv')}
bf={key(x):x for x in get('bf16.csv')}
old={x['key']:x for x in get('native.csv')}
mathid={str(x['id']):int(x['index']) for x in json.loads(Z.read('math_plan.json')) if 'index' in x}
Q,K='qumix_k4v4','dllm_kvq_k4v4'
folders={'lcb':'dream_h23_lcb_v6_175_k4v4_24576_v1','omni201':'dream_h45_omni201_k4v4_h17_h34d_24576_v1'}
snap={}
for ds,name in folders.items():
 for root0 in (T,B):
    d=root0/name
    if not (d/'protocol.json').is_file():continue
    proto=(d/'protocol.json').read_bytes();cfg=json.loads(proto)
    assert cfg.get('cap')==24576 and cfg.get('block',32)==32 and cfg.get('threshold',.9)==.9
    (O/(ds+'_'+('tmp' if root0==T else 'data')+'_protocol.json')).write_bytes(proto)
    sub=d/'results' if ds=='omni201' else d
    snap[ds,sub]=(sha(proto),set(sub.glob('*.json')))
def bit(x):
 return {'0':0,'1':1,'True':1,'False':0}.get(str(x))
def fetch(r,arm):
 ds,i=key(r);k=r['key'];m=r['mode'];v=bf.get((ds,i),{}) if arm=='bf16' else br[k,arm]
 grade=bit(v.get('correct') if arm=='bf16' else r[arm])
 if arm!='bf16' and v.get('trace_sha'):
    g=path(trace(Path(v['input'])));return load(g,v['trace_sha'],grade,'frozen')
 if arm=='bf16' and ds in ('aime','omni'):
    a=old.get(f'{ds}_{i}_bf16')
    if a and a.get('trace_sha'):return load(path(trace(Path(a['file']))),a['trace_sha'],grade,'frozen')
 if ds=='math' and arm=='bf16' and v.get('sha'):
    gid=mathid.get(i)
    if gid is not None:
        f=path(B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1'/('%03d_bf16.json'%gid))
        if trace(f).is_file() and f.is_file():
            raw=f.read_bytes();assert sha(raw)==v['sha']
            x=json.loads(raw);sig=x.get('trace_sha') or x.get('trace_sha256')
            if sig:return load(trace(f),sig,grade,'legacy')
 if arm!='bf16' or not v.get('sha') or ds not in folders:return None
 label={'bf16':'bf16','native':m+'_control','h17':m+'_h17'}[arm]
 stem=i+'_'+label
 found=[]
 for (dataset,d),(sig,files) in snap.items():
    if dataset!=ds:continue
    f=d/(stem+('_base' if ds=='omni201' else '')+'.json')
    if f not in files:continue
    raw=f.read_bytes();x=json.loads(raw)
    assert str(x['id'])==i and x['sig']==sig and 0<len(x['token_ids'])<=24576
    if ds=='lcb':assert x['arm']==label
    else:assert x['key']==stem and x['arm']=='base'
    frozen=arm=='bf16' and v.get('sha')
    if frozen:assert sha(raw)==v['sha']
    y=grade
    if ds=='omni201' and d/(stem+'.json') in files:
        summary=json.loads((d/(stem+'.json')).read_bytes())
        assert summary['sig']==sig and summary['row']['source_sha']==x['trace_sha']
        y=bit(summary['row']['correct']);assert grade is None or grade==y
    found.append(load(trace(f),x['trace_sha'],y,'frozen' if frozen else 'refresh'))
 if not found:return None
 assert len({a['sha'] for a in found})==1,'conflicting tmp/data copies'
 return max(found,key=lambda a:a['grade'] is not None)
def load(g,h,y,src):
 b=g.read_bytes();assert sha(b)==h,g
 return dict(blob=b,sha=h,file=str(g),grade=y,src=src)
def walk(a):
 with gzip.GzipFile(fileobj=io.BytesIO(a['blob'])) as fh:
    for line in fh:
        x=json.loads(line)
        if isinstance(x,list):
            b,s,q,_,c,h,t,p=x[:8]
            x=dict(block=b,step=s,q=q,chosen=c,hidden=h,tokens=t,probs=p)
        b=x['block'];h=x['hidden'];t=x['tokens'];p=x['probs'];c=sorted(x['chosen'])
        assert len(t)==len(p)==len(set(h))==len(h) and c and set(c)<=set(h) and len(c)==len(set(c))
        assert all(math.isfinite(z) for z in p)
        yield dict(raw=x,b=b,h=sorted(h),c=c,t=dict(zip(h,t)),p=dict(zip(h,p)),q=sorted(x['q']))
def commits(x):return [(x['b']+j,x['t'][j]) for j in x['c']]
def state(x):return x['b'],x['h']
def tops(x):
 p=sorted(x['p'].values(),reverse=True)
 return p[0],p[0]-p[1] if len(p)>1 else None
def inspect_step(t,a,b,h,same):
 ac,bc=set(a['c']),set(b['c']);u=ac|bc
 kind='token' if ac==bc else 'count' if len(ac)!=len(bc) else 'single_swap' if len(ac)==1 else 'multi_swap'
 top,gap=tops(a);bt,bg=tops(b)
 equal=all(a['t'][j]==b['t'][j] for j in u)
 allsame=a['t']==b['t']
 t.update(kind=kind,block=a['b'],step=a['raw']['step'],hidden=len(a['h']),native_count=len(ac),bf_count=len(bc),native_top=top,bf_top=bt,native_gap=gap,bf_gap=bg,native_choice=enc(commits(a)),bf_choice=enc(commits(b)),same_union=int(equal),same_all=int(allsame),strict_swap=int(kind=='single_swap' and allsame),strict_notie=int(kind=='single_swap' and allsame and gap>0 and bg>0),mixed=int(any(a['t'][j]!=b['t'][j] for j in ac&bc)),same_count=int(len(ac)==len(bc)),count_delta=len(ac)-len(bc),only_native=enc(sorted(ac-bc)),only_bf=enc(sorted(bc-ac)))
 if kind=='single_swap':
    j=a['c'][0];l=b['c'][0]
    t.update(distance=abs(l-j),nat_at_bf=a['p'][l],bf_at_nat=b['p'][j],nat_lead=a['p'][j]-a['p'][l],bf_lead=b['p'][l]-b['p'][j],bf_rank_native=1+sum(v>b['p'][j] for v in b['p'].values()),native_rank_bf=1+sum(v>a['p'][l] for v in a['p'].values()))
 flags=[k for k,v in [('prefix_lt32',a['b']<32),('multi_native',len(ac)!=1),('one_hidden',len(a['h'])<=1),('top_gt060',top>.60),('gap_gt002',gap is not None and gap>.02)] if v]
 t.update(gate=int(not flags),blocked_by='|'.join(flags),primary_gate=flags[0] if flags else 'eligible')
 t['h17_state']='unavailable' if h is None else 'different_prefix' if not same or state(h)!=state(a) else 'matched'
 if t['h17_state']!='matched':return
 t.update(h17_matches_bf=int(commits(h)==commits(b)),h17_choice=enc(commits(h)),h17_inputs_equal=int(h['q']==a['c'] and h['t']==a['t'] and h['p']==a['p']))
 x=h['raw']
 if not t['h17_inputs_equal']:reason='inputs_differ'
 elif h['c']!=a['c']:reason='restored' if t['h17_matches_bf'] else 'other_change'
 elif flags:reason=flags[0]
 elif 'local' not in x:reason='local_unobserved'
 elif x['local'] in ac:reason='local_kept'
 elif x.get('margin',1)<.01:reason='margin_lt001'
 else:reason='review'
 t.update(h17_reason=reason,local=x.get('local'),margin=x.get('margin'))
def analyze(t,a,b,h):
 it=walk(h) if h else iter(())
 same=True;prev=[];first=None
 for n,(x,y) in enumerate(zip_longest(walk(a),walk(b)),1):
    if x is None or y is None:t['status']='end_censored';break
    z=next(it,None)
    if state(x)!=state(y):t['status']='mask_mismatch';break
    if z and z['q']!=z['c'] and first is None:first=n
    if commits(x)!=commits(y):
        t.update(status='split',split=n)
        inspect_step(t,x,y,z,same)
        if t.get('edit') is not None:t['delay']=t['edit']-n
        elif first is not None:t['delay']=first-n
        evidence.write(enc(dict(case=t['case'],arm=t.get('arm','native'),n=n,prior=prev,native=x['raw'],bf=y['raw'],h17=z['raw'] if z else None,matched=t['h17_state']))+'\n')
        return
    same=bool(same and z and state(x)==state(z) and commits(z)==commits(x))
    prev=(prev+[[x['raw'],y['raw']]])[-3:]
 t.setdefault('status','end_censored')


from collections import deque
pool={key(x):x for x in get('paired_cases.csv') if x['endpoint']=='plain' and x['group'] in ('aime83','pilot20','new181','math500','lcb175') and x['bf'] in ('0','1')}
assert Counter(x['cell'] for x in pool.values())==dict(zip(['000','001','010','011','100','101','110','111'],[146,22,15,20,32,33,21,461]))
focus={'101','110'}
work=[r for r in per if key(r) in pool]
assert len(work)==len(set((key(r),r['mode']) for r in work))==1500
print('Frozen 54 targets + 696 controls, 1500 rows')
def token_type(s):
 if s is None:return 'missing'
 if not s.strip():return 'space'
 if any(i.isdecimal() for i in s):return 'number'
 if re.search(r'[+\-*/=<>%^]|\\(frac|sum|sqrt|times|cdot)',s):return 'operator'
 if any(i.isalpha() for i in s):return 'word'
 return 'punct'
first={};count=Counter();before=Counter()
with Z.open('checks.jsonl.gz') as fp,gzip.GzipFile(fileobj=fp) as h:
 for line in h:
    x=json.loads(line);k=x['key']
    if x['swap']:
        first.setdefault(k,x);count[k]+=1
save('first_edits',list(first.values()))
def compare(t,c,h):
 # Compare common committed positions, maintaining both streams in pass order.
 d=[{},{}];speed=deque(maxlen=32);firstpass=None;offset=None;matched=0
 for n,pair in enumerate(zip_longest(walk(c) if c else (),walk(h)),1):
    a,z=pair
    if z and n==t.get('edit'):
        assert z['c']!=z['q']
        t['prev_speed']=sum(speed)/len(speed) if speed else None
        t['prior_passes']=len(speed)
        t['input_equal']=int(bool(a and matched==n-1 and state(a)==state(z) and a['p']==z['p'] and a['t']==z['t'] and a['c']==z['q']))
        t['speed_before_edit']=len(z['q'])
    if z:speed.append(len(z['c']))
    if not c:
        if n>=t.get('edit',0):break
        continue
    if matched==n-1 and a and z and state(a)==state(z) and commits(a)==commits(z):matched=n
    for j,x in enumerate(pair):
        if not x:continue
        for pos,token in commits(x):
            if pos<0:continue
            d[j][pos]=token
            if pos in d[1-j] and token!=d[1-j][pos]:
                if firstpass is None:firstpass=n
                if offset is None or pos<offset:offset=pos
    if firstpass and all(x is None or x['b']>offset for x in pair):break
 if not c:return
 t.update(first_token_pass=firstpass,first_output_offset=offset,common_commit_passes=matched,token_status='difference' if firstpass else 'same_observed' if d[0]==d[1] else 'unequal_coverage')
 if firstpass:t['edits_by_token_diff']=sum(j<=firstpass for j in editpasses[t['case']])
editpasses=defaultdict(list)
with Z.open('checks.jsonl.gz') as fp,gzip.GzipFile(fileobj=fp) as h:
 for line in h:
    e=json.loads(line)
    if e['swap']:editpasses[e['key']].append(e['pass_id'])
errors=[];out=[];links=[]
def safe(r,arm):
 try:
    a=fetch(r,arm)
    if a:links.append(dict(case=r['key'],arm=arm,file=a['file'],sha=a['sha']))
    return a
 except Exception:
    errors.append(dict(case=r['key'],stage=arm,error=traceback.format_exc()))
def outputs(r,arm):
 v=br[r['key'],arm]
 if not v.get('input_sha'):return
 f=path(v['input'])
 if not f.is_file():return
 raw=f.read_bytes();assert sha(raw)==v['input_sha']
 x=json.loads(raw)
 t=next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if type(x.get(k))==list),None)
 if not t or not all(type(j)==int for j in t):return
 if arm=='native' and r['ds'] in ('aime','omni'):
    a=old[r['key']]
    if a.get('extension'):
        u=path(a['extension']).read_bytes();assert sha(u)==a['extension_sha']
        s=json.loads(u)['token_ids'];assert s[:len(t)]==t;t=s
 return t
def output_compare(r,t):
 a,b=outputs(r,'native'),outputs(r,'h17')
 if not a or not b:return
 n=next((j for j,(u,v) in enumerate(zip(a,b)) if u!=v),None)
 t.update(output_first_diff=n,output_status='token' if n!=None else 'same' if len(a)==len(b) else 'length_only',native_length=len(a),h17_length=len(b))
 if n!=None:t.update(native_token=a[n],h17_token=b[n])


def detail(t,c,b,h):
 for tag,x in [('native',c),('bf16',b),('h17',h)]:t[tag+'_trace']=int(x is not None)
 if c and b:
    analyze(t,c,b,h)
    if t.get('split') and t.get('edit'):
        t['relative']='before' if t['delay']<0 else 'at' if not t['delay'] else 'after'
    if t.get('status')=='split' and t.get('kind')!='token' and t.get('h17_state')=='matched':
        t['position_restored']=int({p for p,u in json.loads(t['h17_choice'])}=={p for p,u in json.loads(t['bf_choice'])})
 else:t['status']='unobserved'
 if h and (c or t.get('edit')):compare(t,c,h)
with gzip.open(O/'evidence.jsonl.gz','wt') as evidence,(O/'checkpoint.jsonl').open('w') as stream:
 for r in work:
    x=pool[key(r)];m='Q' if r['mode']==Q else 'K';k=r['key'];a=int(r['native']);u=int(r['h17'])
    assert (a,u)==(int(x[m.lower()+'0']),int(x[m.lower()+'1']))
    ds='omni' if r['ds']=='omni201' else r['ds']
    g=x['cell'];role=('lost' if not a else 'retained') if g in focus else 'control'
    t=dict(case=k,ds=r['ds'],dataset=ds,id=r['id'],mode=m,cell=g,role=role,bf=int(x['bf']),native=a,h17=u,delta=u-a,outcome=['wrong','fixed','spoiled','preserved'][2*a+u],native_loop=bit(bool(int(r['native_terminal']))) if r['native_terminal'] else None,h17_loop=bit(bool(int(r['h17_terminal']))) if r['h17_terminal'] else None,bf_length=x['bf_len'],legacy=x['legacy'],swaps=count[k],profile_known=int(x.get(m+'_swaps','')!=''))
    if t['profile_known']:assert count[k]==int(x[m+'_swaps'])
    if k in first:
        e=first[k];t.update(edit=e['pass_id'],edit_block=e['block'],edit_step=e['step'],edit_hidden=e['hidden'],edit_top=e['top'],edit_gap=e['gap'],edit_margin=e['margin'],edit_distance=e['distance'],deferred=token_type(e.get('old_text')),promoted=token_type(e.get('new_text')),first_local_bf=e.get('category'))
    c,b,h=[safe(r,f) for f in ('native','bf16','h17')]
    try:output_compare(r,t)
    except Exception:errors.append(dict(case=k,stage='output',error=traceback.format_exc()))
    try:detail(t,c,b,h)
    except Exception:
        errors.append(dict(case=k,stage='compare',error=traceback.format_exc()));t['status']='review'
    out.append(t);stream.write(enc(t)+'\n')
    if len(out)%100==0:print('Checked',len(out),'/ 1500 errors',len(errors));stream.flush()
save('cases',out);save('target54_both',[t for t in out if t['role']!='control'])
save('controls',[t for t in out if t['role']=='control']);save('sources',links);save('errors',errors)
def med(v,k):
 w=[r[k] for r in v if r.get(k)!=None]
 return float(np.median(w)) if w else None
def summarize(v):
 t=dict(n=len(v),fixed=sum(r['delta']==1 for r in v),spoiled=sum(r['delta']==-1 for r in v),bf_native_traces=sum(r['bf16_trace']*r['native_trace'] for r in v),edits=sum('edit' in r for r in v),splits=sum(r.get('status')=='split' for r in v),strict=sum(r.get('strict_notie',0) for r in v),position_comparable=sum('position_restored' in r for r in v),position_restored=sum(r.get('position_restored',0) for r in v))
 for k in ('before','at','after'):t[k]=sum(r.get('relative')==k for r in v)
 for k in ('output_first_diff','edit','edit_block','edit_top','edit_gap','edit_margin','edit_distance','edit_hidden','prev_speed','delay','first_output_offset','edits_by_token_diff','native_loop','h17_loop'):
    w=[r[k] for r in v if r.get(k)!=None];t[k+'_n']=len(w);t[k+'_median']=med(v,k);t[k+'_mean']=sum(w)/len(w) if w else None
 return t
def groupby(v,fields):
 d=defaultdict(list)
 for r in v:d[tuple(r.get(k) for k in fields)].append(r)
 return d
summ=[]
for ds in ['all','aime','omni','math','lcb']:
 v=[r for r in out if ds in ('all',r['dataset'])]
 for fields in [('mode','role'),('mode','cell'),('mode','role','outcome'),('mode','role','kind'),('mode','role','h17_reason'),('mode','role','promoted'),('mode','role','deferred'),('mode','role','relative'),('mode','role','first_local_bf')]:
    for key0,w in groupby(v,fields).items():
        z=dict(dataset=ds,grouping='/'.join(fields),**dict(zip(fields,key0)),**summarize(w));summ.append(z)
        if ds=='all' and fields==('mode','role'):print(*key0,{k:z[k] for k in 'n fixed spoiled bf_native_traces edits splits position_comparable position_restored before at after'.split()})
save('summary',summ)
pairs=[]
for kp,v in groupby(out,('ds','id')).items():
 q,k=sorted(v,key=lambda x:x['mode'],reverse=True)
 assert q['mode']=='Q' and k['mode']=='K'
 pairs.append(dict(ds=kp[0],id=kp[1],cell=q['cell'],**{r['mode']+'_'+j:y for r in v for j,y in r.items() if j not in ('ds','id','cell')}))
save('paired',pairs);save('targets_wide',[r for r in pairs if r['cell'] in focus])

# Predict net trajectory benefit at the first accepted proposal. Labels are paired run outcomes.
cols='edit edit_block edit_step edit_hidden edit_top edit_gap edit_margin edit_distance prev_speed'.split()
cats=['number','word','operator','space','punct','missing']
def feature(r):
 return [float(r[k]) for k in cols]+[float(r[k]==s) for k in ('deferred','promoted') for s in cats]
def auc(v):
 a=[r['score'] for r in v if r['delta']==1];b=[r['score'] for r in v if r['delta']==-1]
 return sum((x>y)+.5*(x==y) for x in a for y in b)/(len(a)*len(b)) if a and b else None
pred=[];models=[];scores=[]
for m in ('Q','K'):
 v=[r for r in out if r['mode']==m and r.get('status')!='review' and r['profile_known'] and all(r.get(j)!=None for j in cols)]
 for scheme in ('hold_benchmark','hold_task'):
    def fold(r):return r['dataset'] if scheme=='hold_benchmark' else int(sha(enc([r['ds'],r['id']]).encode())[:8],16)%5
    vv=[]
    for f in sorted(set(map(fold,v))):
        train=[r for r in v if fold(r)!=f];test=[r for r in v if fold(r)==f]
        if len(train)<20:continue
        X=np.array([feature(r) for r in train]);y=np.array([r['delta'] for r in train])
        mu=X.mean(0);sd=X.std(0);sd[sd<1e-9]=1;X=(X-mu)/sd
        w=np.linalg.solve(X.T@X+25*np.eye(len(mu)),X.T@(y-y.mean()))
        models.append(dict(mode=m,scheme=scheme,fold=f,train=len(train),test=len(test),mean=enc(mu.tolist()),sd=enc(sd.tolist()),coef=enc(w.tolist()),bias=float(y.mean())))
        for r in test:
            score=float(y.mean()+((np.asarray(feature(r))-mu)/sd)@w)
            vv.append(dict(case=r['case'],mode=m,scheme=scheme,fold=f,role=r['role'],dataset=r['dataset'],delta=r['delta'],score=score,enable=int(score>0)))
    pred+=vv
    for ds in ['all','aime','omni','math','lcb']:
        a=[r for r in vv if ds in ('all',r['dataset'])]
        if not a:continue
        z=dict(mode=m,scheme=scheme,dataset=ds,n=len(a),fixed=sum(r['delta']==1 for r in a),spoiled=sum(r['delta']==-1 for r in a),auc_fixed_spoiled=auc(a),enabled=sum(r['enable'] for r in a),always_net=sum(r['delta'] for r in a),routed_net=sum(r['delta']*r['enable'] for r in a))
        scores.append(z)
        if ds=='all':print('OOF',z)
save('predictions',pred);save('models',models);save('validation',scores)
meta=dict(source=expected,selection='H57 Suite plain 750 BF graded IDs. BF Q K cells 101 and 110 targeted. Other six controls. Matched grades, not randomized. MATH legacy conditional and LCB preliminary.',split='First unequal commits on equal observed prefix. A token-first split ends comparison. before/at/after refers to pass index, not necessarily common state. Position restored requires equal observed prefix and same BF positions, h17_matches_bf also checks tokens. Negative delay=edit first.',response='First pass where an output position has unequal observed tokens in native and H17. Earliest output offset separately. Unobserved tails censored. prev_speed=commits per pass over up to 32 previous H17 passes. No imputed BF ranking. Missing profile is unknown.',model='Exploratory ridge lambda 25, separate Q and K. All eligible edited tasks. First proposal before commit, after local recomputation. Target whole H17 minus native grade. AUC among changed outcomes only. Gate chooses entire H17 continuation vs native, not individual swap utility. No causal inference. Same dataset-ID held together. No semantic cross-benchmark dedup.',features=cols+[k+'_'+s for k in ('deferred','promoted') for s in cats])
(O/'design.json').write_text(json.dumps(meta,indent=2))
print('H58 scanned',len(out),'target rows',sum(r['role']!='control' for r in out),'read/analysis errors',len(errors),'missing traces are listed in cases.csv')
print('Descriptive and exploratory only. No GPU, generation or solution execution.')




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
A=B/'h54_offline_20261225_140716_p3nY25.zip'
expected='21e808b5d25780baf3e16aee8871f47f2919848964cb85c5df59cb80652adea2'
assert digest(A)==expected,'H54 checksum mismatch'
Z=zipfile.ZipFile(A)
def get(n):
 b=Z.read(n);(O/n).write_bytes(b);return parse(b)
def key(x):return x['ds'],x['id']
hist={r['case']:r for r in get('inventory.csv')}
per=get('h51_per_id.csv')
br={(x['case'],x['arm']):x for x in get('h51_branches.csv')}
bf={key(x):x for x in get('h51_bf16.csv')}
old={x['key']:x for x in get('h51_native.csv')}
mathid={}
if 'h51_math_plan.json' in Z.namelist():
 mathid={str(x['id']):int(x['index']) for x in json.loads(Z.read('h51_math_plan.json'))}
assert len(hist)==len(per)==1950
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
 return int(x) if str(x) in ('0','1','True','False') else None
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
 if ds not in folders:return None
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


errors=[];inventory=[];treated=[];drift=[];cache={}
def issue(tag):errors.append(dict(case=k,stage=tag,detail=traceback.format_exc()))
meta=dict(h54=expected,scope='H54 all 1950 planned rows plus available new H45 and H23 files for these IDs. Grades from H51 and H45 only. LCB preliminary. No H17 substitution for missing native.',event='First unequal chosen set or token after identical observed commits and masks. Count includes mixed count and position changes. Token-first stops comparison. Strict: single vs single, same token IDs at ALL hidden positions. Strict_notie also positive top gaps. Positions relative to generated output, pass one-based.',gates='All blockers overlap, primary follows code order. Actual H17 reason only when prefixes and inputs agree. No counterfactual recovery estimated.',analysis='BF-correct subset: native error rate early vs later split. Pooled within benchmark by overlap, early pass <=10 exploratory. Exact paired McNemar Q/K on shared tasks. No causal inference; missing/ungraded excluded per metric. No GPU.',python=platform.python_version())
(O/'design.json').write_text(enc(meta))
print('H55 CPU',len(per),'rows. Verified H54',expected)
with gzip.open(O/'evidence.jsonl.gz','wt') as evidence,(O/'checkpoint.jsonl').open('w') as ck:
 for num,r in enumerate(sorted(per,key=key),1):
    ds,i=idx=key(r);k=r['key'];prev54=hist[k];p='Q' if r['mode']==Q else 'K'
    t=dict(case=k,ds=ds,id=i,group=r['group'],dataset={'omni201':'Omni','omni':'Omni','aime':'AIME','math':'MATH','lcb':'LCB'}[ds],mode=p,edit=int(prev54['edit']) if prev54.get('edit') else None,old_kind=prev54['base_reason'],old_split=prev54['base_split'])
    if idx not in cache:cache.clear()
    obj={}
    for arm in ('bf16','native','h17'):
        try:
            if arm=='bf16' and idx in cache:v=cache[idx]
            else:v=fetch(r,arm)
            if arm=='bf16':cache[idx]=v
            if v:
                obj[arm]=v
                for f in ('file','sha','grade','src'):t[arm+'_'+f]=v[f]
        except Exception:issue(arm)
    if 'bf16' in obj and 'native' in obj:
        try:analyze(t,obj['native'],obj['bf16'],obj.get('h17'))
        except Exception:issue('compare');t['status']='error'
    else:t['status']='missing_'+'_'.join(f for f in ('bf16','native') if f not in obj)
    if 'bf16' in obj and 'h17' in obj:
        u={j:t[j] for j in ('case','ds','id','dataset','mode','group','bf16_grade','h17_grade','edit')}
        u['arm']='H17'
        try:analyze(u,obj['h17'],obj['bf16'],None)
        except Exception:issue('treated');u['status']='error'
        for f in ('gate','blocked_by','primary_gate','h17_state','delay'):u.pop(f,None)
        treated.append(u)
    if t['old_split']:
        oldkind='position' if t.get('kind') in ('count','single_swap','multi_swap') else t.get('kind')
        t['reproduced']=int(str(t.get('split'))==t['old_split'] and oldkind==t['old_kind'])
        if not t['reproduced']:drift.append(t)
    inventory.append(t);ck.write(enc(t)+'\n')
    if num%100==0 or num==len(per):ck.flush();print('Scanned',num,'issues',len(errors),'H54 mismatches',len(drift))
save('h17_vs_bf',treated)
for p in ('Q','K'):print('Separate H17/BF',p,dict(Counter(x.get('kind',x['status']) for x in treated if x['mode']==p)))
save('cases',inventory);save('read_errors',errors);save('h54_mismatches',drift)
rows=[x for x in inventory if x['status']=='split']
save('first_split',rows);save('excluded',[x for x in inventory if x['status']!='split'])
save('strict',[x for x in rows if x['strict_swap']])
for e in errors[:2]:print(e)
def median(g,k):
 a=[x[k] for x in g if x.get(k)!=None]
 return float(np.median(a)) if a else None
def groups(g):
 yield 'ALL',g
 for d in sorted({x['dataset'] for x in g}):yield d,[x for x in g if x['dataset']==d]
def agg(g):
 a=[x for x in g if x.get('bf16_grade')==1 and x.get('native_grade') in (0,1)]
 b=[x for x in g if x.get('native_grade') in (0,1) and x.get('h17_grade') in (0,1)]
 w=sum(x['native_grade']<x['h17_grade'] for x in b);l=sum(x['native_grade']>x['h17_grade'] for x in b)
 return dict(n=len(g),bf_right_graded=len(a),lost=sum(1-x['native_grade'] for x in a),loss_rate=(sum(1-x['native_grade'] for x in a)/len(a) if a else None),paired_H17=len(b),fixed=w,spoiled=l,median_pass=median(g,'split'),median_block=median(g,'block'),median_step=median(g,'step'),median_top=median(g,'native_top'),median_gap=median(g,'native_gap'),median_delay=median(g,'delay'))
summary=[];gates=[];timing=[];rng=np.random.default_rng(55001)
for p in ('Q','K'):
 v=[x for x in inventory if x['mode']==p]
 print(p,'coverage',dict(Counter(x['status'] for x in v)),'H54 reproduced',sum(x.get('reproduced',0) for x in v),'of',sum(bool(x['old_split']) for x in v))
 for d,g in groups([x for x in rows if x['mode']==p]):
    single=[x for x in g if x['kind']=='single_swap']
    print(p,d,len(g),dict(Counter(x['kind'] for x in g)),'strict',sum(x['strict_swap'] for x in g),'strict no tie',sum(x['strict_notie'] for x in g))
    subset={'all':g,'position':[x for x in g if x['kind']!='token'],'strict':[x for x in g if x['strict_swap']],'strict_notie':[x for x in g if x['strict_notie']],'same_union_single':[x for x in single if x['same_union']],'more_native':[x for x in g if x['count_delta']>0],'less_native':[x for x in g if x['count_delta']<0]}
    for kind in ('token','count','single_swap','multi_swap'):subset[kind]=[x for x in g if x['kind']==kind]
    for cat,h in subset.items():
        s=dict(mode=p,dataset=d,kind=cat,**agg(h));summary.append(s)
        if d=='ALL' and cat in ('strict','single_swap','count'):print(p,cat,'pass/block/step',s['median_pass'],s['median_block'],s['median_step'],'top/gap',s['median_top'],s['median_gap'],'lost/BF right',s['lost'],s['bf_right_graded'])
        if cat not in ('position','strict','single_swap'):continue
        for field in ('primary_gate','blocked_by','h17_reason'):
            counter=Counter()
            for x in h:
                if field=='blocked_by':counter.update(x[field].split('|') if x[field] else ['eligible'])
                else:counter[x.get(field,'unverified')]+=1
            for reason,n in counter.items():gates.append(dict(mode=p,dataset=d,subset=cat,type=field,reason=reason,count=n,total=len(h)))
            if d=='ALL' and cat=='single_swap':print(p,cat,field,dict(counter))
 for cat in ('position','single_swap','strict'):
    g=[x for x in rows if x['mode']==p and x['kind']!='token' and (cat=='position' or (cat=='single_swap' and x['kind']==cat) or (cat=='strict' and x['strict_swap'])) and x.get('bf16_grade')==1 and x.get('native_grade') in (0,1)]
    for label,flag in [('pass10',lambda x:x['split']<=10),('first_block',lambda x:x['block']<=0)]:
        total=est=0;zboot=np.zeros(20000)
        for d,h in groups(g):
            a,b=[np.array([1-x['native_grade'] for x in h if flag(x)==yes]) for yes in (True,False)]
            timing.append(dict(mode=p,subset=cat,rule=label,dataset=d,early=len(a),lost_early=int(a.sum()),late=len(b),lost_late=int(b.sum())))
            if d=='ALL' or not len(a) or not len(b):continue
            w=len(a)*len(b)/(len(a)+len(b));total+=w;est+=w*(a.mean()-b.mean())
            zboot+=w*(rng.binomial(len(a),a.mean(),len(zboot))/len(a)-rng.binomial(len(b),b.mean(),len(zboot))/len(b))
        if total:
            lo,hi=np.percentile(100*zboot/total,[2.5,97.5])
            timing.append(dict(mode=p,subset=cat,rule=label,dataset='stratified',diff_pp=100*est/total,lo=lo,hi=hi))
            print(p,cat,label,'loss early-late pp %.2f bootstrap [%.2f,%.2f]'%(100*est/total,lo,hi))
save('summary',summary);save('gates',gates);save('timing',timing)
idx={(x['ds'],x['id'],x['mode']):x for x in rows}
pairs=[];tests=[]
for q in rows:
 if q['mode']!='Q':continue
 k=idx.get((*key(q),'K'))
 if not k:continue
 a=dict(ds=q['ds'],id=q['id'],dataset=q['dataset'],Q=q['kind'],K=k['kind'],Qpass=q['split'],Kpass=k['split'],same_pass=int(q['split']==k['split']),same_choice_at_same_split=int(q['split']==k['split'] and q['native_choice']==k['native_choice']))
 for p,x in [('Q',q),('K',k)]:
    for label,val in [('single',x['kind']=='single_swap'),('count',x['kind']=='count'),('token',x['kind']=='token'),('strict',x['strict_swap']),('strict_notie',x['strict_notie']),('early_position',x['kind']!='token' and x['split']<=10)]:a[p+label]=int(val)
 pairs.append(a)
for d,g in groups(pairs):
 for label in ('single','count','token','strict','strict_notie','early_position'):
    w=sum(x['Q'+label]>x['K'+label] for x in g);l=sum(x['Q'+label]<x['K'+label] for x in g)
    tests.append(dict(dataset=d,metric=label,n=len(g),Qonly=w,Konly=l,p=exact(w,l)))
 subset=sorted([t for t in tests if t['dataset']==d],key=lambda t:t['p']);adj=0.
 for j,t in enumerate(subset):
    adj=max(adj,min(1.,t['p']*(len(subset)-j)));t['holm']=adj
    if d=='ALL':print('Paired',t)
save('paired',pairs);save('paired_tests',tests)
print('Exploratory; no causal claims. Missing traces and ungraded answers are never counted as failures.')
print('PARTIAL_REVIEW' if errors or drift or not rows else 'COMPLETE','errors',len(errors),'mismatches',len(drift),'paired',len(pairs))



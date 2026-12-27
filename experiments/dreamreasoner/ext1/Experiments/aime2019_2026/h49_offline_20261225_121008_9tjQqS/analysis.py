import csv,json,gzip,hashlib,sys,io,zipfile,shutil,traceback
from pathlib import Path
from collections import defaultdict,Counter,deque
O=Path(__file__).resolve().parent
B=Path.cwd()
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda f:json.loads(f.read_bytes())
def records(f):return list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
def save(name,v):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in v for k in r)) or ['key'])
        w.writeheader();w.writerows(v)
def terminal(t):
    for k in range(1,min(256,len(t)//3)+1):
        n=max(64,3*k)
        if len(t)>=n and t[-n:-k]==t[-n+k:]:return k
    return 0
def candidates(x):
    h=x['hidden'];s=x['probs']
    if len(x['q'])!=1 or len(h)<2 or max(s)>.60:return []
    assert len(x['chosen'])==1
    return sorted(h,key=lambda k:(-s[h.index(k)],k!=x['q'][0],k))
def target(hist,rb,onset,trigger):
    first=None
    for j,x in enumerate(hist,1):
        if not rb<=x['block']<trigger:continue
        order=candidates(x)
        if not order:continue
        if first is None:first=j
        if any(x['block']+v<onset and v not in x['chosen'] for v in order):return j
    return first or 0

def detect(t):
    # Equivalent earliest end and shortest period, testing only matching last tokens.
    loc=defaultdict(deque)
    for i,x in enumerate(t):
        prev=loc[x]
        while prev and i-prev[0]>256:prev.popleft()
        end=i+1
        if end>=256:
            for a in reversed(prev):
                p=i-a
                if 3*p>end:break
                lo=end-max(256,3*p)
                if t[lo:end-p]==t[lo+p:end]:
                    while lo and t[lo-1]==t[lo+p-1]:lo-=1
                    return lo,end,p
        prev.append(i)
    return None

def analyze(t,n,blob,d):
    hit=detect(t);onset,end,p=hit or (len(t),len(t),0)
    seen={};hist=[];swaps=0
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        for j,line in enumerate(stream,1):
            x=json.loads(line)
            if isinstance(x,list):
                b,step,q,_,ch,h,u,pr=x[:8]
                x=dict(block=b,step=step,q=q,chosen=ch,hidden=h,tokens=u,probs=pr)
            b=x['block'];h=x['hidden'];ch=x['chosen']
            if j==1:
                floor=lambda v,off=b:off+32*((v-off)//32)
                trigger=min(len(t),floor(end-1)+32) if hit else len(t)
                active=bool(hit and trigger<24576)
                rb=max(0,floor(onset)-64) if active else trigger
            if active and b<trigger:hist.append(x)
            swaps+=set(ch)!=set(x['q'])
            assert ch and len(h)==len(x['probs'])==len(x['tokens'])
            for k,v in enumerate(ch):
                pos=b+v
                if pos>=n:continue
                token=x['committed'][k] if x.get('committed') is not None else x['tokens'][h.index(v)]
                assert 0<=pos and pos not in seen and token==t[pos],(j,pos)
                seen[pos]=token
    assert len(seen)==n and j==d.get('passes',j) and swaps==d['changed'],(len(seen),n,j,swaps)
    limit=24576-(trigger-rb)
    if active:limit-=limit%32
    first=target(hist,rb,onset,trigger) if active else 0
    unknown=active and trigger>n
    if first and unknown:
        x=hist[first-1]
        if any(x['block']+v<onset and v not in x['chosen'] for v in candidates(x)):unknown=False
    action=('no_alarm' if not hit else 'cap' if not active else 'recover_pass' if unknown else
            'no_candidate' if not first else 'budget_check' if hist[first-1]['block']>=limit else 'replay')
    r=dict(length=len(t),trace_tokens=n,passes=j,terminal=terminal(t),alarm=int(bool(hit)),onset=onset if hit else None,
           detected=end if hit else None,period=p,trigger=trigger if hit else None,rollback=rb if active else None,
           discarded=trigger-rb,limit=limit,action=action,first=None,last_block=int(bool(hit) and trigger==len(t)),
           suffix_missing=int(n<len(t)),signal_after_trace=int(bool(hit) and end>n))
    if action=='replay':
        x=hist[first-1];order=candidates(x);b=x['block'];v=x['chosen'][0]
        alt=[k for k in order if k!=v];far=[k for k in alt if abs(k-v)>=17]
        pick=far[0] if far else min(alt,key=lambda k:(-abs(k-v),order.index(k)))
        r.update(first=first,block=b,step=x['step'],old_position=b+v,position=b+pick,rank=order.index(pick)+1,
            distance=abs(pick-v),fallback=int(not far),candidate=x['tokens'][x['hidden'].index(pick)],
            confidence=x['probs'][x['hidden'].index(pick)],state_sha=sha(json.dumps(x,sort_keys=True).encode()))
    return r,(hist[first-1] if action=='replay' else None)


import os,re,time,math,traceback,platform
import numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
M=['qumix_k4v4','dllm_kvq_k4v4']
T=Path('/tmp')/('evgeniystep-dream-%d-v1'%os.getuid())
def root(n):
    a=T/n;b=B/n
    if (a/'protocol.json').exists():
        if (b/'protocol.json').exists():assert digest(a/'protocol.json')==digest(b/'protocol.json'),n
        return a
    return b
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def bit(x):
    return {'1':1,'0':0,'True':1,'False':0}.get(str(x))
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def snap(f,label):
    t=O/label;t.write_bytes(f.read_bytes());return t
def tr(f):return f.with_suffix('.jsonl.gz')
def first(blob):
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as s:x=json.loads(next(s))
    if isinstance(x,list):
        b,step,q,_,ch,h,u,pr=x[:8];x=dict(block=b,step=step,q=q,chosen=ch,hidden=h,tokens=u,probs=pr)
    return {k:x[k] for k in ('block','q','chosen','hidden','tokens','probs')}
def data(f,sig=None):
    x=read(f);t=x['token_ids']
    assert 0<len(t)<=24576 and len(t)==x.get('length',len(t)),f
    if sig:assert x['sig']==sig,f
    blob=tr(f).read_bytes()
    assert sha(blob)==x.get('trace_sha',x.get('trace_sha256',sha(blob))),f
    return dict(x=x,t=t,blob=blob,first=first(blob),file=str(f),raw=digest(f),y=bit(x.get('correct')))
def valid_d(f,key,source,t,expected=None):
    x=read(f)
    assert x['key']==key and x['source_sha']==source and digest(tr(f))==x['trace_sha']
    assert x['spent']==len(x['token_ids'])+x['discarded']<=24576 and x['token_ids'][:x['rollback']]==t[:x['rollback']]
    if expected:
        for k in ('first','limit','trigger','rollback','position','old_position'):assert int(expected[k])==int(x[k]),k
    return x
P=B/'dream_omni30_k4v4_h17_h21_24576_v1'
L=root('dream_h23_lcb_v6_175_k4v4_24576_v1')
H=B/'dream_h43_math500_h17_h34d_24576_v1'
W=root('dream_h44_math500_native_24576_v1')
U=root('dream_h45_omni201_k4v4_h17_h34d_24576_v1')
A=B/'dream_h17_recent32_margin01_24576_v1'
R=B/'dream_h37_native_rewind_24576_v2'
J=B/'h21_offline_20261220_074857_EPE5bK'
old=B/'dream_qumix_k4v4_math500_native_b32_t09_g16384_v1'
print('H49 CPU',time.strftime('%FT%TZ',time.gmtime()),platform.python_version(),np.__version__)
roots=dict(omni=P,lcb=L,math=H,h44=W,h45=U,h37=R)
sigs={};files={};plans={}
for ds,d in roots.items():
    files[d]={x.name for x in d.glob('*.json')}
    files[d/'results']={x.name for x in (d/'results').glob('*.json')}
    print(ds,d)
    for n in ('plan.json','protocol.json','per_id.csv','h21_routes.csv','h21_frozen.json','summary.txt'):
        if (d/n).is_file():snap(d/n,ds+'_'+n)
    f=O/(ds+'_protocol.json')
    if f.exists():
        sigs[d]=digest(f);p=read(f)
        assert p.get('cap',24576)==24576
        if ds in ('omni','lcb'):assert p['sha']['plan.json']==digest(O/(ds+'_plan.json'))
    if ds not in ('h37','h44'):plans[d]=read(O/(ds+'_plan.json'))
def exists(f):return f.name in files[f.parent]
oof={(x['id'],x['mode']):x for x in records(snap(J/'predictions.csv','aime_predictions.csv')) if x['window']=='first' and x['target']=='benefit'}
assert len(oof)==166
native={x['key']:x for x in records(snap(B/'h37_cpu_20261222_095845_LgoFHk/all.csv','native.csv'))}
h36={x['key']:x for x in records(snap(B/'h36_cpu_20261222_083124_239ynN/all.csv','H36.csv')) if x['arm']=='H17'}
assert len(h36)==226
audit={x['id']:x for x in records(snap(B/'math43audit_20261224_221225_iDhxXH/paired.csv','math_audit.csv')) if x['mode']==M[0]}
D=B/'dream_h34_rewind_24576_v1/h34.zip'
assert digest(D)=='4aa1a0a8fa29f2d2eaccc9735c12b72d36510480b39240b4a7a021fc2e5c8f76'
arc=zipfile.ZipFile(D)
def legacy(ds,i,m):
    key=f'{ds}_{i}_{m}';v=native[key];f=B/v['file'];c=data(f)
    assert c['raw']==v['json_sha'] and sha(c['blob'])==v['trace_sha']
    if v['extension']:
        e=B/v['extension'];assert digest(e)==v['extension_sha']
        u=read(e)['token_ids'];assert u[:len(c['t'])]==c['t'];c['t']=u
    c.update(y=bit(v['correct']),legacy=v)
    h=None
    if key in h36:
        b=h36[key];h=data(B/b['file'])
        assert h['raw']==b['source_sha'] and sha(h['blob'])==b['trace_sha']
        h.update(y=bit(b['correct']),legacy=b)
    return c,h
def new(d,k,arm):
    f=d/'results'/(k+'_'+arm+'.json')
    if not exists(f):return None
    a=data(f,sigs[d]);x=a['x']
    assert x['key']==k and x['arm']==arm
    f=f.with_name(k+'.json')
    if exists(f):
        y=read(f);r=y['row']
        assert y['sig']==sigs[d] and r['key']==k and r['id']==x['id']
        a['y']=int(r['h17'] if d==H else r['correct'])
        if d==W:
            assert y['trace_sha']==x['trace_sha'] and y['token_ids']==a['t']
            a['prefix']=r.get('prefix_match','')
        else:
            assert x['trace_sha']==r['source_sha']
            a.update(summary=r,final=y['token_ids'],after=int(r['hybrid'] if d==H else r['final_correct']))
    return a
def getbranch(ds,i,m,j):
    if ds in ('aime','omni'):return legacy(ds,i,m)
    if ds=='lcb':
        out=[]
        for arm in [m+'_control',m+'_h17']:
            f=L/(i+'_'+arm+'.json')
            a=data(f,sigs[L]) if exists(f) else None
            if a:assert str(a['x']['id'])==i and a['x']['arm']==arm
            out.append(a)
        return out
    if ds=='omni201':
        return [new(U,i+'_'+m+'_'+a,'base') for a in ('control','h17')]
    k=j['key'];h=new(H,k,'H17')
    assert h and h['x']['prompt']==j['prompt']
    if m==M[0] and audit[i]['action']=='reuse_if_prefix_invariant':
        f=old/('%03d_qumix.json'%j['index']);x=read(f)
        assert x['id']==i and x['prompt']==j['prompt'] and x['gold']==j['gold'] and x['protocol_hash']==digest(old/'protocol.json')
        t=next((x[k] for k in ['token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens'] if isinstance(x.get(k),list)),None)
        if t is not None:assert len(t)==int(audit[i]['length'])<16384
        c=dict(x=x,t=t,first=None,blob=None,file=str(f),raw=digest(f),y=int(audit[i]['baseline']))
    else:c=new(W,k,'native')
    return c,h
def outcome(r,a):
    ds=r['ds'];t=a['t'];r['input']=a['file'];r['input_sha']=a['raw']
    r['picked_correct']=a['y']
    if t is None:return 'review_tokens'
    r.update(length=len(t),terminal=terminal(t))
    def reuse(k,y):
        r.update(correct=y,evidence=k)
        return 'reuse'
    if 'legacy' in a:
        v=a['legacy'];r.update(alarm=v['alarm'])
        if r['use_h17']:
            if not int(v['edit']):return reuse('H36 unchanged',a['y'])
            stem=v['key']+'_D'
            if stem+'.json' not in arc.namelist():return 'replay'
            d=json.loads(arc.read(stem+'.json'))
            assert d['source_sha']==a['raw'] and sha(arc.read(stem+'.jsonl.gz'))==d['trace_sha']
            assert all(int(v[k])==d[k] for k in ('first','limit','trigger','rollback','position'))
            assert d['spent']<=24576 and bit(v['after'])==int(d['correct'])
            r['D_trace']=d['trace_sha']
            return reuse('H34-D',int(d['correct']))
        if v['action'] in ('no_alarm','cap','no_candidate'):return reuse(v['action'],a['y'])
        r.update({k:v.get(k) for k in ('first','limit','trigger','position','rollback','action')})
        f=R/(v['key']+'.json')
        if not exists(f):return 'replay' if v['action']=='replay' else 'review_'+v['action']
        d=valid_d(f,v['key'],a['raw'],t,v if v['action']=='replay' else None)
        assert d['protocol']==sigs[R]
        r['D_trace']=d['trace_sha']
        return reuse('H37',int(d['correct']))
    hit=detect(t);r['alarm']=int(bool(hit))
    if not hit:
        if 'summary' in a:assert not a['summary']['replay'] and a['final']==t
        return reuse('no_alarm',a['y'])
    r.update(onset=hit[0],detected=hit[1],period=hit[2])
    if not a['blob']:
        return 'review_missing_trace'
    z,state=analyze(t,len(t),a['blob'],a['x'])
    r.update({k:z.get(k) for k in ('first','trigger','rollback','limit','action','old_position','position','rank','state_sha')})
    if state is not None:states.write(enc(dict(key=r['key'],state=state))+'\n')
    if z['action'] in ('cap','no_candidate','no_alarm'):return reuse(z['action'],a['y'])
    if z['action']!='replay' or not 0<=z['position']<z['limit']:return 'review_budget'
    if ds=='omni201' and not r['use_h17']:
        if 'summary' in a:
            assert not a['summary']['replay'] and a['final']==t
        return 'replay'
    if 'summary' in a:
        v=a['summary'];assert v['replay']==1
        assert all(v[k]==z[k] for k in ('first','trigger','limit','rollback','old_position','position'))
        f=Path(a['file']).with_name(v['key']+'_D.json')
        d=read(f);assert d['sig']==a['x']['sig'] and d['trace_sha']==v['final_sha']==digest(tr(f))
        assert d['plan']['source_trace']==sha(a['blob']) and d['token_ids']==a['final'] and len(a['final'])+z['discarded']<=24576
        r['D_trace']=d['trace_sha']
        return reuse('H43-D' if ds=='math' else 'H45-D',a['after'])
    if r['use_h17'] and ds in ('math','omni201'):return 'pending_D_existing_queue'
    return 'replay'
work=[]
for i in [*range(60,90),*range(2005,2065)]:
    if i==62:continue
    for m in M:work.append(('aime',str(i),m,'aime83' if (str(i),m) in oof else 'aime_extra',None))
for i,j in plans[P].items():
    for m in M:work.append(('omni',i,m,'pilot20' if float(j['difficulty'])>=6 else 'pilot10',j))
for j in plans[U]:
    if j['is_h17'] or j['mode']=='bf16':continue
    if j['id'] in plans[P]:
        assert j['prompt']==plans[P][j['id']]['prompt']
        continue
    work.append(('omni201',j['id'],j['mode'],'new181',j))
for j in plans[H]:work.append(('math',j['id'],j['mode'],'math500',j))
for i,j in plans[L].items():
    for m in M:work.append(('lcb',i,m,'lcb175',j))
assert len(work)==len(set((d,i,m) for d,i,m,_,_ in work))==1950,len(work)
print('Snapshot',len(work),'task/quantizer pairs')
design=dict(cap=24576,primary='h17D - nativeD, by quantizer and benchmark, paired; positive favors H17',family='Holm 8: AIME83, Omni201, MATH500, LCB175 x 2. Missing tests treated as p=1. Exploratory interim data.',uncertainty='Exact two-sided McNemar, unadjusted percentile bootstrap on paired IDs x50000 seed 20261225. Bounds independent of sampling uncertainty.',limits='Missing D not replaced by wrong. H48 diagnostic only. Old QuMix MATH EOS conditional on invariant prefix. Omni pilot overlaps Omni201. No pooling of quantizers.')
(O/'design.json').write_text(enc(design))
grades={};issues=[];h48inputs=[]
for f in sorted(B.glob('h48_cpu_*/per_id.csv')):
    g=snap(f,'snapshot_'+f.parent.name+'.csv')
    h48inputs.append(dict(path=str(f),sha=digest(g),finished=int((f.parent/'FINISHED').exists())))
    for e in records(g):
        if e['arm'] not in [m+'_'+k for m in M for k in ('control','h17')]:continue
        grades.setdefault((e['id'],e['arm'],e['sha'],e['trace_sha']),[]).append((e,f.parent.name))
save('h48_inputs',h48inputs)
print('H48 snapshots',h48inputs)
rows=[];branches=[]
with gzip.open(O/'states.jsonl.gz','wt') as states,(O/'checkpoint.jsonl').open('w') as stream:
    for ds,i,m,group,j in work:
        key=f'{ds}_{i}_{m}'
        rec=dict(ds=ds,id=i,mode=m,group=group,key=key,question=(j.get('question_id',i) if j else i),conditional=0)
        try:
            c,h=getbranch(ds,i,m,j)
            if ds=='math' and c and c['blob'] is None:rec['conditional']=1
            if ds=='math' and m==M[0] and c and c['blob'] is not None:rec['prefix_check']=c.get('prefix','unverified')
            if c and h and c['first'] and h['first']:rec['same_first']=int(c['first']==h['first'])
        except Exception:
            issues.append(dict(key=key,stage='load',error=traceback.format_exc()));c=h=None;rec['read_error']=1
        for arm,a in [('native',c),('h17',h)]:
            v=dict(ds=ds,id=i,mode=m,group=group,case=key,key=key+'_'+arm,arm=arm,use_h17=int(arm=='h17'))
            result=None;act='input_error' if rec.get('read_error') else 'missing_base'
            if not a and ds=='aime' and group=='aime_extra' and arm=='h17' and not rec.get('read_error'):act='outside_H17'
            if a:
                try:
                    v['trace_sha']=sha(a['blob']) if a['blob'] else None
                    if ds=='lcb':
                        tag=m+('_control' if arm=='native' else '_h17')
                        items=grades.get((i,tag,a['raw'],v['trace_sha']),[])
                        a['y']=None
                        if items:
                            e,src=items[-1]
                            assert e['question']==rec['question']
                            v.update(h48=src,grade_status=e['status'],code_sha=e['code_sha'])
                            known={bit(t['ok']) for t,_ in items if bit(t['ok']) is not None}
                            assert len(known)<=1,'conflicting H48 grades'
                            if known:a['y']=next(iter(known))
                        else:v['grade_status']='not_graded'
                    act=outcome(v,a)
                    if act=='reuse':
                        result=bit(v.get('correct'))
                        if result is None:act='grade_needed'
                except Exception:
                    act='review_error';result=None
                    issues.append(dict(key=key,stage=arm,error=traceback.format_exc()))
            v.update(decision=act,after_D=result)
            rec.update({arm:a['y'] if a else None,arm+'D':result,arm+'_status':act,arm+'_alarm':v.get('alarm'),arm+'_terminal':v.get('terminal'),arm+'_evidence':v.get('evidence'),arm+'_grade':v.get('grade_status')})
            branches.append(v)
        rec['delta']=rec['h17D']-rec['nativeD'] if rec['h17D']!=None and rec['nativeD']!=None else None
        rows.append(rec);stream.write(enc(rec)+'\n')
        if len(rows)%100==0:stream.flush();print('Checked',len(rows),'/',len(work),'issues',len(issues))
save('per_id',rows);save('branches',branches);save('errors',issues)
save('changes',[x for x in rows if x['delta']])
save('needed',[v for v in branches if v['decision']=='replay'])
save('unresolved',[v for v in branches if v['decision']!='reuse'])
save('grading',[v for v in branches if v['ds']=='lcb' and v.get('input') and v.get('picked_correct') is None])
for e in issues[:3]:print(e['key'],e['error'])
groups={'AIME83':['aime83'],'Omni201':['pilot20','new181'],'MATH500':['math500'],'LCB175':['lcb175'],'OmniPilot30':['pilot20','pilot10'],'OmniNew181':['new181'],'AIMEextra6':['aime_extra'],'OmniUnion211':['pilot20','pilot10','new181']}
primary=list(groups)[:4]
stats=[];bounds=[];counts=[];four=[]
rng=np.random.default_rng(20261225)
def paired(v,x,y):
    g=[r for r in v if r[x]!=None and r[y]!=None]
    n=len(g);d=[r[y]-r[x] for r in g];w=d.count(1);l=d.count(-1);k=w+l
    t=dict(n=n,before=sum(r[x] for r in g),after=sum(r[y] for r in g),wins=w,losses=l,ties=n-k)
    if n:
        p=min(1.,2*sum(math.comb(k,u) for u in range(min(w,l)+1))/2**k)
        draws=rng.multinomial(n,[w/n,l/n,(n-k)/n],size=50000)
        lo,hi=np.percentile((draws[:,0]-draws[:,1])*100/n,[2.5,97.5])
        t.update(delta_pp=round(100*(w-l)/n,4),p=p,lo=round(float(lo),4),hi=round(float(hi),4),degenerate=int(w==n or l==n or k==0))
    return t
def span(v):
    n=len(v)
    low=sum((r['h17D'] or 0)-(1 if r['nativeD']==None else r['nativeD']) for r in v)
    hi=sum((1 if r['h17D']==None else r['h17D'])-(r['nativeD'] or 0) for r in v)
    return dict(n=n,missing_nativeD=sum(r['nativeD']==None for r in v),missing_h17D=sum(r['h17D']==None for r in v),min_net=low,max_net=hi,min_pp=round(100*low/n,3) if n else None,max_pp=round(100*hi/n,3) if n else None)
for title,gg in groups.items():
    for m in M:
        sub=[r for r in rows if r['group'] in gg and r['mode']==m]
        assert len({r['id'] for r in sub})==len(sub)
        if title in primary:assert len(sub)==dict(AIME83=83,Omni201=201,MATH500=500,LCB175=175)[title]
        for arm in ('native','h17'):
            counts.append(dict(dataset=title,mode=m,arm=arm,total=len(sub),**Counter(r[arm+'_status'] for r in sub)))
        for scope,v in [('all',sub),('both_baselines_graded',[r for r in sub if r['native']!=None and r['h17']!=None])]:
            bounds.append(dict(dataset=title,mode=m,scope=scope,**span(v)))
        complete=[r for r in sub if all(r[x]!=None for x in ('native','h17','nativeD','h17D'))]
        four.append(dict(dataset=title,mode=m,n=len(complete),**{x:sum(r[x] for r in complete) for x in ('native','h17','nativeD','h17D')}))
        for scope,v in [('available',sub),('same_four',complete),('without_legacy',[r for r in sub if not r['conditional']])]:
            if scope=='without_legacy' and len(v)==len(sub):continue
            for x,y in [('nativeD','h17D'),('native','h17'),('native','nativeD'),('h17','h17D'),('native','h17D')]:
                stats.append(dict(dataset=title,mode=m,scope=scope,x=x,y=y,total=len(v),**paired(v,x,y)))
family=[t for t in stats if t['dataset'] in primary and t['scope']=='available' and t['x']=='nativeD' and t['y']=='h17D']
assert len(family)==8
floor=0.
for k,t in enumerate(sorted(family,key=lambda z:z.get('p',1))):
    floor=max(floor,min(1.,(8-k)*t.get('p',1)))
    if t['n']:t['holm8']=floor
save('comparisons',stats);save('primary',family);save('bounds',bounds);save('counts',counts);save('four_way',four)
print('H49 H17+D vs native+D | both known only | positive favors H17')
for t in family:
    title=t['dataset'];m=t['mode'];n=t['n']
    print('\n',title,m,'paired',n,'/',t['total'],'native+D -> H17+D',t['before'],'->',t['after'],'W/L/T',t['wins'],t['losses'],t['ties'])
    if n:print(' delta pp',t['delta_pp'],'CI95', (t['lo'],t['hi']) if not t['degenerate'] else 'degenerate bootstrap','p',round(t['p'],6),'Holm8',round(t['holm8'],6))
    for z in bounds:
        if z['dataset']==title and z['mode']==m:print(' bounds',z['scope'],'n',z['n'],'net',z['min_net'],z['max_net'],'pp',z['min_pp'],z['max_pp'])
    for z in counts:
        if z['dataset']==title and z['mode']==m:print(' ',z['arm'],{k:v for k,v in z.items() if k not in ('arm','dataset','mode','total')})
print('Unique branch inventory (includes pilot and extra)',Counter(v['decision'] for v in branches))
print('Issues',len(issues),'conditional legacy rows',sum(r['conditional'] for r in rows))
print('Missing replays are unknown. Available pairs may overrepresent nonloops. H48 preliminary. No GPU or candidate execution. See design.json.')


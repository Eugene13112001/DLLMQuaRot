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


def score_first(fit,prompt,x):
    v=sorted(x['probs'],reverse=True);t=v[0];g=t-v[1] if len(v)>1 else 1.
    k=len(x['q'])
    gate=x['block']>=32 and k==1 and len(v)>1 and t<=.6 and g<=.02
    features={**prompt_features(prompt),**snapshot([[k,t,sum(v)/len(v),g,g<=.02,t<=.6,t<.9,gate,0,0]])}
    assert set(features)==set(fit['cols'])
    a=np.array([features[k] for k in fit['cols']])
    return float(np.r_[1.,(a-fit['mu'])/fit['sd']]@fit['w']),features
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
print('H47 CPU',time.strftime('%FT%TZ',time.gmtime()),platform.python_version(),np.__version__)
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
models=read(O/'omni_h21_frozen.json')
for m in M:
    other=read(O/'lcb_h21_frozen.json')[m]
    assert models[m]['cols']==other['cols'] and all(np.allclose(models[m][k],other[k],rtol=0,atol=1e-10) for k in ('mu','sd','w'))
for d in [P,L]:
    a='omni' if d==P else 'lcb'
    assert read(O/(a+'_protocol.json'))['sha']['h21_frozen.json']==digest(O/(a+'_h21_frozen.json'))
routes={}
for ds in ['omni','lcb']:
    f=O/(ds+'_h21_routes.csv')
    if f.exists():
        for r in records(f):routes[ds,r['id'],r['mode']]=r['selected']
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
def passes(a):
    with gzip.GzipFile(fileobj=io.BytesIO(a['blob'])) as h:
        for line in h:
            x=json.loads(line)
            if isinstance(x,list):
                b,step,q,_,ch,hidden,tokens,probs=x[:8]
                x=dict(block=b,step=step,q=q,chosen=ch,hidden=hidden,tokens=tokens,probs=probs)
            yield x
def rawstate(x):
    return [x[k] for k in ('block','hidden','q','tokens','probs')]
def observe(key,c,h):
    a=iter(passes(c)) if c and c['blob'] else None
    seen=[];blocks=[];stop='eos';pcount=0;bad=False
    for x in passes(h):
        if x['block'] not in blocks:
            if len(blocks)==4:stop='four_blocks';break
            blocks.append(x['block'])
        pcount+=1
        if a is not None:
            z=next(a,None)
            if not z or rawstate(z)!=rawstate(x) or z['chosen']!=z['q']:bad=True
        q=x['q'];ch=x['chosen'];Hid=x['hidden']
        if 'local' in x:
            assert len(q)==1 and len(Hid)>1 and x['block']>=32
            v=x['probs'];u=x['local_probs'];lt=x['local_tokens']
            assert len(v)==len(u)==len(lt)==len(Hid)
            l=x['local'];k=Hid.index(l);j=Hid.index(q[0])
            assert u[k]==max(u)
            z=dict(key=key,block=x['block'],step=x['step'],pass_index=pcount,flip=int(l!=q[0]),
              stable=int(lt[k]==x['tokens'][k] and lt[j]==x['tokens'][j]),lead=u[k]-u[j],
              shift=float(np.mean(np.abs(np.array(v)-u))),margin=float(x['margin']))
            seen.append(z);events.write(enc(z)+'\n')
        if set(q)!=set(ch):
            assert 'local' in x
            stop='before_swap';break
    n=len(seen)
    return dict(local_n=n,local_any=int(n>0),flip_rate=sum(x['flip'] for x in seen)/max(n,1),
        clean_rate=sum(x['flip']*x['stable'] for x in seen)/max(n,1),
        mean_shift=sum(x['shift'] for x in seen)/max(n,1),mean_lead=sum(x['lead'] for x in seen)/max(n,1),
        prefix_passes=pcount,prefix_stop=stop,prefix_ok='proxy' if a is None else 'mismatch' if bad else 'matched')
def initial(x):
    h=x['hidden'];p=x['probs']
    assert len(p)==len(h)>0 and all(0<=v<=1 for v in p)
    ix=sorted(range(len(p)),key=lambda i:(-p[i],h[i]))
    v=[p[i] for i in ix];t=v[0]
    return dict(take=len(x['q']),hidden=len(h),top=t,avg=float(np.mean(v)),gap=t-v[1] if len(v)>1 else 1.,
        gap3=t-v[2] if len(v)>2 else 1.,close_count=sum(t-z<=.02 for z in v)-1,
        spread=float(np.std(v)),distance=abs(h[ix[0]]-h[ix[1]]) if len(v)>1 else 0)
cols={'A':['take','hidden','top','avg','gap'],'B':['take','hidden','top','avg','gap','gap3','close_count','spread','distance'],
'C':['local_any','flip_rate','clean_rate','mean_shift','mean_lead']}
protocol=dict(features=cols,target='H17 correctness minus native, before D',ridge=20,threshold=0,
 window='first 4 decoder blocks including partial, end immediately at pre-swap probe; C local rates on eligible checks only; zero if none',
 train='pooled AIME83 both quantizers, same year excluded from both for AIME predictions; all other rows frozen AIME fit',
 baselines='native, always H17, H21 benefit_first (legacy text baseline only)',primary='B vs native before rewind on paired external math rows with matched first state; other comparisons exploratory',
 limits='Existing outcomes previously examined. No retuning. Reconstructed only. Conditional proxy separate. LCB ungraded.',cap=24576)
(O/'design.json').write_text(enc(protocol))
def collect(r,j):
    ds,i,m,key=[r[k] for k in ['ds','id','mode','key']]
    c,h=getbranch(ds,i,m,j)
    if not (c or h):return 'pending'
    for k,a in [('control',c),('h17',h)]:
        if not a:continue
        r.update({k:a['y'],k+'_file':a['file'],k+'_sha':a['raw'],k+'_trace':sha(a['blob']) if a['blob'] else None,k+'_length':len(a['t']) if a['t'] else None})
        if a['t']:r[k+'_loop']=int(bool(terminal(a['t'])))
        if a['x'].get('prompt') is not None:assert a['x']['prompt']==j['prompt']
    x=c['first'] if c else None;y=h['first'] if h else None
    if not (x or y):return 'no_first'
    u=x or y
    assert u['block']<32 and u['q']==u['chosen']
    r['first_source']='control' if x else 'H17_proxy'
    r['match']='proxy' if not x else 'control_only' if not y else 'matched' if x==y else 'mismatch'
    r.update(initial(u))
    features.write(enc(dict(key=key,first=u))+'\n')
    if h:r.update(observe(key,c,h))
    if ds=='aime' and (i,m) in oof:r['H21']=float(oof[i,m]['score'])
    else:r['H21']=score_first(models[m],j['prompt'],u)[0]
    if (ds,i,m) in routes:assert routes[ds,i,m]==m+('_h17' if r['H21']>0 else '_control')
    for k,a in [('control',c),('h17',h)]:
        if not a:continue
        v=dict(ds=ds,key=key+'_'+k,use_h17=int(k=='h17'))
        try:act=outcome(v,a)
        except Exception as e:
            act='review_error';bad.append(dict(key=key,stage=k,error=repr(e),detail=traceback.format_exc()))
        r[k+'_action']=act;r[k+'_D']=v.get('correct')
        decisions.append(dict(v,case=key,branch=k,decision=act))
    return 'ready'
out=[];bad=[];decisions=[]
with gzip.open(O/'states.jsonl.gz','wt') as states,gzip.open(O/'first.jsonl.gz','wt') as features,gzip.open(O/'checks.jsonl.gz','wt') as events,(O/'checkpoint.jsonl').open('w',encoding='utf8') as stream:
    for ds,i,m,group,j in work:
        r=dict(ds=ds,id=i,mode=m,group=group,key=f'{ds}_{i}_{m}',year=(2024 if int(i)<90 else 2025 if int(i)<2035 else 2026) if ds=='aime' else 0)
        try:
            if ds=='aime':j=read(B/'dream_kvq4_trace_dreamreasoner_aime90_v1'/f'kvq_{i}.json')['meta']
            r['status']=collect(r,j)
        except Exception as e:
            r['status']='review';bad.append(dict(key=r['key'],stage='collect',error=repr(e),detail=traceback.format_exc()))
        out.append(r);stream.write(enc(r)+'\n')
        if len(out)%100==0:stream.flush();print('Checked',len(out),'/',len(work),'issues',len(bad))
save('inventory',out);save('branch_plans',decisions);save('errors',bad)
print('Coverage',Counter(r['status'] for r in out),'first',Counter(r.get('match') for r in out),'prefix',Counter(r.get('prefix_ok') for r in out))
for e in bad[:3]:print(e['key'],e['detail'])
def paired(r):
    return r['status']=='ready' and r.get('control')!=None and r.get('h17')!=None and r.get('match') in ('matched','proxy')
def usable(r,k):
    return r['status']=='ready' and r.get('match')!='mismatch' and (k!='C' or r.get('prefix_ok') in ('proxy','matched'))
weights=[]
for k,fields in cols.items():
    for yr in [0,2024,2025,2026]:
        train=[r for r in out if r['group']=='aime83' and paired(r) and usable(r,k) and r['year']!=yr]
        assert len(train)>0,(k,yr,'missing AIME input')
        ids={r['id'] for r in train if sum(t['id']==r['id'] for t in train)==2}
        train=[r for r in train if r['id'] in ids]
        assert len(ids)>=10,(k,yr,len(ids))
        X=np.array([[r[f] for f in fields] for r in train],float)
        y=np.array([r['h17']-r['control'] for r in train],float)
        mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
        Z=np.column_stack([np.ones(len(X)),(X-mu)/sd])
        pen=np.eye(Z.shape[1]);pen[0,0]=0
        w=np.linalg.solve(Z.T@Z+20*pen,Z.T@y)
        weights.append(dict(method=k,excluded_year=yr,n=len(train),ids=sorted(ids),fields=fields,mean=mu.tolist(),sd=sd.tolist(),w=w.tolist()))
        print('Fit',k,'held out',yr,'AIME IDs',len(ids))
        for r in out:
            if (r['year'] if r['group']=='aime83' else 0)!=yr or not usable(r,k):continue
            if yr:assert r['id'] not in ids
            r[k]=float(np.r_[1.,(np.array([r[f] for f in fields])-mu)/sd]@w)
(O/'models.json').write_text(enc(weights))
pred=[];plans_out=[]
for r in out:
    if r['status']!='ready':continue
    for k in ('H21','A','B','C'):
        if k not in r or not usable(r,k):continue
        on=int(r[k]>0);a='h17' if on else 'control'
        action=r.get(a+'_action','missing_H17' if r['ds']=='aime' and on else 'pending')
        row=dict(key=r['key'],group=r['group'],mode=r['mode'],id=r['id'],variant=k,score=r[k],on=on,branch=a,source=r['match'],prefix=r.get('prefix_ok'),action=action,control=r.get('control'),always=r.get('h17'),selected=r.get(a),with_D=r.get(a+'_D'),always_D=r.get('h17_D'),loop=r.get(a+'_loop'))
        pred.append(row)
        if action in ('replay','missing_H17'):plans_out.append(row)
save('scores',out);save('predictions',pred);save('needed',plans_out)
def exact(w,l):
    d=w+l;return min(1.,2*sum(math.comb(d,i) for i in range(min(w,l)+1))/2**d)
summ=[];tests=[]
sets={'aime83':['aime83'],'extra6':['aime_extra'],'omni30':['pilot20','pilot10'],'omni_new':['new181'],'omni201':['new181','pilot20'],'math500':['math500'],'lcb':['lcb175']}
for title,groups in sets.items():
    for m in M:
        pool=[r for r in out if r['group'] in groups and r['mode']==m]
        common=[r for r in pool if usable(r,'C')]
        print(title,m,'available common pairs',len(common),'of',len(pool))
        for subset in ('first_matched','matched','proxy','including_proxy'):
            rr=[r for r in common if subset=='including_proxy' or (r['match']==r['prefix_ok']==subset)]
            if subset=='first_matched':rr=[r for r in pool if paired(r) and r['match']=='matched']
            if not rr:continue
            for k in ('H21','A','B','C'):
                if subset=='first_matched' and k=='C':continue
                def pick(r):return 'h17' if r[k]>0 else 'control'
                v=[r for r in rr if paired(r)]
                base=sum(r['control'] for r in v);a=sum(r['h17'] for r in v);t=sum(r[pick(r)] for r in v)
                q=[r for r in v if r.get('h17_D')!=None and r.get('control_D')!=None]
                loops=[r for r in rr if r.get('control_loop')!=None and r.get('h17_loop')!=None]
                line=dict(group=title,mode=m,subset=subset,variant=k,n=len(rr),on=sum(r[k]>0 for r in rr),checks=sum(r['local_n'] for r in rr),loop_pairs=len(loops),loops_control=sum(r['control_loop'] for r in loops),loops_h17=sum(r['h17_loop'] for r in loops),loops_selected=sum(r[pick(r)+'_loop'] for r in loops),graded=len(v),control=base,h17=a,selected=t,paired_D=len(q),always_D=sum(r['h17_D'] for r in q),selected_D=sum(r[pick(r)+'_D'] for r in q))
                summ.append(line)
                if subset=='including_proxy' or (subset=='first_matched' and k=='B'):
                    print(subset,k,'ON',line['on'],'/',len(rr),'loops',line['loops_selected'],'/',len(loops),'base/H17/gated',f'{base}/{a}/{t} of {len(v)}' if v else 'ungraded','D common',len(q),line['always_D'],line['selected_D'])
                for label,before in [('control','control'),('H17','h17'),('H21',None),('H17+D','h17_D')]:
                    g=q if label=='H17+D' else v
                    if not g:continue
                    delta=[r[pick(r)+('_D' if label=='H17+D' else '')]-r[before or ('h17' if r['H21']>0 else 'control')] for r in g]
                    w=delta.count(1);l=delta.count(-1)
                    tests.append(dict(group=title,mode=m,subset=subset,variant=k,vs=label,n=len(g),wins=w,losses=l,delta_pp=100*sum(delta)/len(g),raw_p=exact(w,l)))
primary=[r for r in tests if r['group'] in ('math500','omni_new') and r['subset']=='first_matched' and r['variant']=='B' and r['vs']=='control']
floor=0
for i,r in enumerate(sorted(primary,key=lambda t:t['raw_p'])):
    floor=max(floor,min(1,(4-i)*r['raw_p']));r['holm4']=floor;print('Primary interim',r)
save('summary',summ);save('paired_tests',tests)
counts=[]
for k in ('H21','A','B','C'):
    v=[r for r in pred if r['variant']==k];c=Counter(r['action'] for r in v)
    counts.append(dict(variant=k,unavailable=len(out)-len(v),**c));print('Coverage',counts[-1])
save('counts',counts)
print('Unique additional jobs across A/B/C',len({(r['key'],r['branch']) for r in plans_out if r['variant']!='H21'}))
print('No GPU. No generated code executed. No LCB pass@1. No new outcomes imputed. C is conditional on probes not changing native state. Proxies separate. No significance claims from interim results.')


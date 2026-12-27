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
print('H51 CPU',time.strftime('%FT%TZ',time.gmtime()),platform.python_version(),np.__version__)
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
design=dict(primary='interaction (H17 - native) QuMix minus (H17 - native) dLLM-KVQ. Plain or both with H34-D. ID within dataset.',statistics='Exact sign flip conditional on independent symmetric paired differences. Holm 8, 4 sets x 2 endpoints. Paired percentile bootstrap by ID 50000 stratified by source seed 20261225. Metrics sign test excludes ties; Holm 21 within each all subset. Other analyses exploratory.',limits='Missing excluded per endpoint, Suite task-weighted, no external dedup across datasets. MATH legacy EOS conditional; H48 preliminary. No causal inference from trajectories after split. Different state histories may have different local checks.',trace='changed_later compares proposed deferred token vs final, math_proxy=digit/operator on either position, early=block start <4096, divergence=first distinct position set or committed token on shared visible prefix, first_local compares local picks including check vs no check.',cap=24576)
import re,functools
from tokenizers import Tokenizer
def tokenizer(cfg):
 from huggingface_hub import hf_hub_download
 paths=[Path(cfg['model'])/'tokenizer.json',Path('../aime90_loop_audit_98d1hpob/tokenizer.json'),Path.home()/'.cache/huggingface/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['revision']/'tokenizer.json']
 try:paths.append(Path(hf_hub_download(cfg['model'],'tokenizer.json',revision=cfg['revision'],local_files_only=True)))
 except Exception:pass
 for f in paths:
  if f.is_file() and sha(f.read_bytes())=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866':
   print('Tokenizer SHA256',sha(f.read_bytes()));return Tokenizer.from_file(str(f))
 raise RuntimeError('No matching offline DreamReasoner tokenizer')
@functools.lru_cache(None)
def word(i):return tok.decode([i],skip_special_tokens=False)
def kind(s):
 t=s.strip()
 if not t:return 'whitespace'
 if any(ch.isdecimal() for ch in t):return 'digit'
 if re.search(r'[=+*/^<>%\xd7\xf7\xb1\u221a\u2211\u2264\u2265\u2260\u2212-]|\\(?:frac|sqrt|cdot|times|sum|prod|pi|binom|leq|geq)',t):return 'operator'
 if any(c.isalpha() for c in t):return 'text'
 return 'other'
work.sort(key=lambda t:(t[0],str(t[1]),M.index(t[2])))
aux=[];metrics={};split=[];both={};bf={};pending_pair={}
def warn(k,stage):aux.append(dict(key=k,stage=stage,error=traceback.format_exc()))
def mean(v):return sum(v)/len(v) if v else None
def pct(x,n):return 100*x/n if n else None
def reference(ds,i,j):
    if ds in ('aime','omni'):
        v=native.get(f'{ds}_{i}_bf16')
        if v:return bit(v['correct']),int(v['length']),'H37',v['trace_sha']
    if ds=='omni201':
        a=new(U,i+'_bf16','base')
        if a and 'summary' in a:return a['y'],len(a['t']),'H45',a['raw']
    if ds=='lcb':
        f=L/(i+'_bf16.json')
        if exists(f):
            a=data(f,sigs[L]);assert a['x']['arm']=='bf16' and str(a['x']['id'])==i
            g=grades.get((i,'bf16',a['raw'],sha(a['blob'])),[])
            assert all(x['question']==j['question_id'] for x,_ in g)
            vals={bit(x['ok']) for x,_ in g}-{None}
            assert len(vals)<=1
            return next(iter(vals),None),len(a['t']),'H48',a['raw']
    if ds=='math' and 'index' in j:
        f=old/('%03d_bf16.json'%j['index'])
        if f.is_file():
            x=read(f)
            for k in ('row','metrics','generation','result','record','output'):
                if isinstance(x.get(k),dict):x={**x[k],**x}
            assert (x['id'],x['gold'],x['prompt'],x['protocol_hash'])==(i,j['gold'],j['prompt'],digest(old/'protocol.json'))
            y=next((bit(x[k]) for k in ('correct','is_correct','accuracy','matched','ok') if k in x),None)
            t=next((x[k] for k in ('token_ids','generated_ids','output_ids','gen_ids','generated_token_ids','tokens') if isinstance(x.get(k),list)),[])
            n=len(t) or int(x.get('length') or 0)
            if 0<n<16384 and x.get('eos',True):return y,n,'legacy_EOS_conditional',digest(f)
            return None,n or None,'legacy_unverified',digest(f)
    return None,None,'missing',None
z35=B/'dream_h35_bf_audit_24576_v1'/'h35.zip'
ref35={};tok=None
if z35.exists():
    try:
        assert digest(z35)=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
        ar35=zipfile.ZipFile(z35)
        ref35={t['key']:t for t in json.loads(ar35.read('plan.json'))}
        assert len(ref35)==226
        tok=tokenizer(json.loads(ar35.read('protocol.json')))
    except Exception:warn('H35','archive_or_tokenizer')
print('BF audits',len(ref35),'tokenizer',bool(tok))
def audit35(k,a):
    j=ref35[k];assert j['source_trace']==sha(a['blob'])
    blob=ar35.read(k+'.jsonl.gz')
    assert sha(blob)==json.loads(ar35.read(k+'.json'))['trace_sha']
    tags={}
    for l in gzip.GzipFile(fileobj=io.BytesIO(blob)):
        x=json.loads(l)
        if x['gate']:tags[x['n']]=x
    return tags
def walk(a):
    with gzip.GzipFile(fileobj=io.BytesIO(a['blob'])) as s:
        for l in s:
            x=json.loads(l)
            if isinstance(x,list):
                b,step,q,_,ch,h,u,pr=x[:8];x=dict(block=b,step=step,q=q,chosen=ch,hidden=h,tokens=u,probs=pr)
            yield x
def profile(k,a):
    tags=audit35(k,a) if k in ref35 else {}
    t=a['t'];n=len(t);events=[];C=Counter();nc=0;np_local=0
    for ix,x in enumerate(walk(a),1):
        changed=set(x['q'])!=set(x['chosen'])
        if 'local' not in x:
            assert not changed and ix not in tags
            continue
        nc+=1;np_local+=int(x['local']!=x['q'][0])
        b=x['block'];h=x['hidden'];q,=x['q'];v,=x['chosen'];p=sorted(x['probs'],reverse=True)
        u=x['tokens'][h.index(q)];w=x['tokens'][h.index(v)]
        e=dict(key=k,step=x['step'],block=b,pass_id=ix,hidden=len(h),top=p[0],gap=p[0]-p[1],margin=x['margin'],old=b+q,new=b+v,local=b+x['local'],swap=int(changed),distance=abs(q-v),old_id=u,new_id=w,old_final=t[b+q] if 0<=b+q<n else None)
        if tags:
            z=tags[ix];assert (z['block'],z['q'],z['chosen'])==(b,x['q'],x['chosen'])
            e.update(bf=b+z['bf_top'],category=z['category'],tie=z['tie'],same=z['same_candidates'])
            C[z['category']]+=1
        if changed:
            if tok is not None:e.update(old_text=word(u),new_text=word(w),math_proxy=int(bool({kind(word(u)),kind(word(w))}&{'digit','operator'})))
            e['changed_later']=int(e['old_final']!=u) if e['old_final']!=None else None
            events.append(e)
        ev.write(enc(e)+'\n')
    s=len(events);checks=nc
    assert s==a['x'].get('changed',s)
    if tags:assert checks==len(tags)
    v=dict(length=n,checks=checks,proposals=np_local,swaps=s,per1k=1000*s/n,accepted_checks=pct(s,checks),accepted_proposals=pct(s,np_local),first_block=events[0]['block'] if s else None,early=sum(e['block']<4096 for e in events),late=sum(e['block']>=4096 for e in events),loop=int(bool(terminal(t))))
    for f in ('top','gap','margin','distance','changed_later','math_proxy'):
        v[f]=mean([e[f] for e in events if e.get(f)!=None])
    if tags:
        net=C['fixed']-C['spoiled']
        v.update(bf_fixed=C['fixed'],bf_spoiled=C['spoiled'],bf_net=net,bf_gain_pp=pct(net,checks),bf_per100=pct(net,s),bf_first=events[0]['category'] if s else None)
    return v
def divergence(a,b):
    from itertools import zip_longest
    d={};stop='end'
    for n,(x,y) in enumerate(zip_longest(walk(a),walk(b)),1):
        if not x or not y:stop='end_one';break
        if (x['block'],x['hidden'])!=(y['block'],y['hidden']):stop='different_mask';break
        for field in ('probs','tokens','q','local','chosen'):
            if x.get(field)!=y.get(field):d.setdefault('first_'+field,n)
        def commits(t):return {p:t['tokens'][t['hidden'].index(p)] for p in t['chosen']}
        if commits(x)!=commits(y):
            stop='position' if set(x['chosen'])!=set(y['chosen']) else 'committed_token'
            d.update(block=x['block'],step=x['step'],q_state=enc(x),kv_state=enc(y));break
    return dict(stop=stop,passes_examined=n,**d)
def diag(ds,i,m,k,j,c,h):
    pair=(ds,i)
    if pair not in bf:
        try:bf[pair]=reference(ds,i,j)
        except Exception:warn(k,'bf16');bf[pair]=(None,None,'review',None)
    if h:
        try:metrics[k]=profile(k,h)
        except Exception:warn(k,'profile')
    if m==M[0]:pending_pair[pair]=(c,h)
    else:
        for arm,a,b in zip(('native','h17'),pending_pair.pop(pair,(None,None)),(c,h)):
            if a and b and a['blob'] and b['blob']:
                try:split.append(dict(ds=ds,id=i,arm=arm,**divergence(a,b)))
                except Exception:warn(k,'prefix_'+arm)


(O/'design.json').write_text(enc(design))
grades={};issues=[];h48inputs=[]
for f in sorted(B.glob('h48_cpu_*/per_id.csv')):
    g=snap(f,'snapshot_'+f.parent.name+'.csv')
    h48inputs.append(dict(path=str(f),sha=digest(g),finished=int((f.parent/'FINISHED').exists())))
    for e in records(g):
        if e['arm'] not in ['bf16']+[m+'_'+k for m in M for k in ('control','h17')]:continue
        grades.setdefault((e['id'],e['arm'],e['sha'],e['trace_sha']),[]).append((e,f.parent.name))
save('h48_inputs',h48inputs)
print('H48 snapshots',h48inputs)
ev=gzip.open(O/'checks.jsonl.gz','wt',encoding='utf8')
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
        diag(ds,i,m,key,j,c,h)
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
ev.close()
save('diagnostic_errors',aux);save('first_divergence',split)
save('bf16',[dict(ds=k[0],id=k[1],correct=v[0],length=v[1],origin=v[2],sha=v[3]) for k,v in bf.items()])
save('trace_metrics',[dict(key=k,**v) for k,v in metrics.items()])
print('Trace diagnostics',len(metrics),'BF35',sum('bf_net' in z for z in metrics.values()),'issues',len(aux))
for e in aux[:3]:print(e['key'],e['error'])
idx={(r['ds'],r['id'],r['mode']):r for r in rows}
assert len(idx)==1950
allids=[];effects=[];shared=[];profile_rows=[];strata=[];grid=[];summary=[];rng=np.random.default_rng(20261225)
for ds,i in sorted({(x,y) for x,y,_ in idx}):
    a,b=[idx[ds,i,m] for m in M]
    assert a['group']==b['group'] and a['question']==b['question']
    ref=bf.get((ds,i),(None,None,'missing',None))
    r=dict(ds=ds,id=i,group=a['group'],question=a['question'],bf=ref[0],bf_len=ref[1],bf_origin=ref[2],legacy=a['conditional'])
    for p,x in [('Q',a),('K',b)]:
        for f in ('native','h17','nativeD','h17D','native_status','h17_status','native_grade','h17_grade','native_terminal','h17_terminal'):
            r[p+f]=x[f]
        r.update({p+'_'+f:t for f,t in metrics.get(x['key'],{}).items()})
    allids.append(r)
    for endpoint,suf in [('plain',''),('rewind','D')]:
        q,u,k,v=[r[p+f+suf] for p in 'QK' for f in ('native','h17')]
        if None in (q,u,k,v):continue
        effects.append(dict(r,endpoint=endpoint,q0=q,q1=u,k0=k,k1=v,dq=u-q,dk=v-k,diff=u-q-v+k,same_start=int(q==k),same_final=int(u==v)))
save('all_ids',allids);save('matched',effects);save('disagreements',[x for x in effects if x['diff']])
save('opposites',[x for x in effects if abs(x['diff'])==2])
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
def inference(v):
    # Distribution of signed sum under within-ID sign symmetry. Magnitudes are 0,1,2.
    a=np.array([r['diff'] for r in v],int);n=len(v);dist=np.ones(1)
    for q in np.abs(a[a!=0]):
        dist=(np.pad(dist,(0,2*q))+np.pad(dist,(2*q,0)))*.5
    p=float(dist[np.abs(np.arange(len(dist))-len(dist)//2)>=abs(a.sum())].sum())
    z=np.zeros(50000)
    for ds in sorted({r['ds'] for r in v}):
        g=[r['diff'] for r in v if r['ds']==ds]
        u,c=np.unique(g,return_counts=True)
        z+=rng.multinomial(len(g),c/len(g),size=len(z))@u
    lo,hi=np.percentile(z*100/n,[2.5,97.5])
    return dict(diff_pp=round(100*float(a.mean()),4),lo=round(float(lo),4),hi=round(float(hi),4),flat=int(z.max()==z.min()),sign_flip_p=min(1.,p),Q_ahead=int(sum(a>0)),K_ahead=int(sum(a<0)),tie=int(sum(a==0)))
def holm(g,col,name,total):
    peak=0
    for i,x in enumerate(sorted(g,key=lambda r:r[col])):
        peak=max(peak,min(1.,(total-i)*x[col]));x[name]=peak
groups['Suite']=sum([groups[x] for x in primary],[])
for name,gg in groups.items():
    allg=[r for r in allids if r['group'] in gg]
    cat='traces';v=allg
    for f in ('length','checks','swaps','per1k','accepted_checks','accepted_proposals','top','gap','margin','distance','changed_later','math_proxy','first_block','early','late','loop','bf_fixed','bf_spoiled','bf_net','bf_gain_pp','bf_per100'):
        z=[(r['Q_'+f],r['K_'+f]) for r in v if r.get('Q_'+f)!=None and r.get('K_'+f)!=None]
        if not z:continue
        plus=sum(a>b for a,b in z);minus=sum(a<b for a,b in z)
        profile_rows.append(dict(dataset=name,subset=cat,metric=f,n=len(z),Q=mean([a for a,b in z]),K=mean([b for a,b in z]),Q_gt=plus,K_gt=minus,ties=len(z)-plus-minus,sign_p=exact(plus,minus)))
    for end in ('plain','rewind'):
        g=[r for r in effects if r['group'] in gg and r['endpoint']==end]
        if not g:continue
        base=dict(dataset=name,endpoint=end)
        for scope,v in [('all',g),('same_wrong',[r for r in g if r['q0']==r['k0']==0]),('same_right',[r for r in g if r['q0']==r['k0']==1]),('same_start',[r for r in g if r['same_start']]),('four_each',[r for r in g if all(r[p+t]!=None for p in 'QK' for t in ('native','h17','nativeD','h17D'))]),('no_legacy',[r for r in g if not r['legacy']])]:
            if not v:continue
            t=dict(base,scope=scope,n=len(v),target=len(allg),conditional=sum(r['legacy'] for r in v),**inference(v))
            for p in ('q','k'):
                d=[r['d'+p] for r in v];w=d.count(1);l=d.count(-1)
                t.update({p+'0':sum(r[p+'0'] for r in v),p+'1':sum(r[p+'1'] for r in v),p+'wins':w,p+'losses':l,p+'pp':round(100*sum(d)/len(d),4),p+'McNemar':exact(w,l)})
            summary.append(t)
        for q in (-1,0,1):
            for k in (-1,0,1):
                ids=[r['ds']+'_'+r['id'] for r in g if r['dq']==q and r['dk']==k]
                grid.append(dict(base,Q_effect=q,K_effect=k,n=len(ids),ids=' '.join(ids)))
        for p in ('q','k'):
            for matched in (0,1):
                for f in (0,1):
                    for y in (0,1):
                        v=[r for r in g if r['bf']==f and r[p+'0']==y and (not matched or r['same_start'])]
                        strata.append(dict(base,quant=p,require_equal_baseline=matched,BF=f,initial=y,n=len(v),fixed=sum(r['d'+p]==1 for r in v),spoiled=sum(r['d'+p]==-1 for r in v),final=sum(r[p+'1'] for r in v)))
        if end=='plain':
            for cat in ['all','Q_better','K_better','both_fixed','both_spoiled','same_wrong','same_right']:
                v=[r for r in g if {'all':True,'Q_better':r['diff']>0,'K_better':r['diff']<0,'both_fixed':r['dq']==r['dk']==1,'both_spoiled':r['dq']==r['dk']==-1,'same_wrong':r['q0']==r['k0']==0,'same_right':r['q0']==r['k0']==1}[cat]]
                for f in ('length','checks','swaps','per1k','accepted_checks','accepted_proposals','top','gap','margin','distance','changed_later','math_proxy','first_block','early','late','loop','bf_fixed','bf_spoiled','bf_net','bf_gain_pp','bf_per100'):
                    z=[(r['Q_'+f],r['K_'+f]) for r in v if r.get('Q_'+f)!=None and r.get('K_'+f)!=None]
                    if not z:continue
                    plus=sum(a>b for a,b in z);minus=sum(a<b for a,b in z)
                    profile_rows.append(dict(dataset=name,subset=cat,metric=f,n=len(z),Q=mean([a for a,b in z]),K=mean([b for a,b in z]),Q_gt=plus,K_gt=minus,ties=len(z)-plus-minus,sign_p=exact(plus,minus)))
        for length in ('lt4k','4to8k','ge8k'):
            v=[r for r in g if r['bf_len'] and ('lt4k' if r['bf_len']<4096 else '4to8k' if r['bf_len']<8192 else 'ge8k')==length]
            if v:shared.append(dict(base,bf_length=length,n=len(v),Q_net=sum(r['dq'] for r in v),K_net=sum(r['dk'] for r in v),**inference(v)))
family=[r for r in summary if r['dataset'] in primary and r['scope']=='all']
holm(family,'sign_flip_p','holm8',8)
for r in profile_rows:
    if r['subset'] in ('all','traces'):
        g=[v for v in profile_rows if v['dataset']==r['dataset'] and v['subset']==r['subset']]
        if 'holm_metrics' not in r:holm(g,'sign_p','holm_metrics',21)
save('effects',summary);save('primary',family);save('metrics_paired',profile_rows);save('bf_groups',strata);save('effect_grid',grid);save('length_groups',shared)
print('Q=QuMix K=dLLM-KVQ. Positive interaction favors QuMix. D applied to BOTH arms in rewind.')
for t in summary:
    if t['dataset'] not in primary+['Suite'] or t['scope']!='all':continue
    print(t['dataset'],t['endpoint'],'common',t['n'],'/',t['target'],'Q',t['q0'],'->',t['q1'],t['qpp'],'pp K',t['k0'],'->',t['k1'],t['kpp'],'pp')
    print(' Q-K',t['diff_pp'],'pp CI',([t['lo'],t['hi']] if not t['flat'] else 'degenerate'),'p',round(t['sign_flip_p'],6),'Holm8',t.get('holm8','exploratory'),'Q/K/tie',t['Q_ahead'],t['K_ahead'],t['tie'])
for t in summary:
    if t['dataset']=='Suite' and t['scope'] in ('same_wrong','same_right','four_each'):print('Suite',t['endpoint'],t['scope'],t['n'],'Q W/L',t['qwins'],t['qlosses'],'K W/L',t['kwins'],t['klosses'])
for z in profile_rows:
    if z['dataset']=='Suite' and z['subset']=='traces':print(z['metric'],'paired',z['n'],'Q/K',round(z['Q'],5),round(z['K'],5),'sign Holm',round(z['holm_metrics'],6))
print('Unique branches',Counter(r['decision'] for r in branches))
print('IDs',len(allids),'issues',len(issues),'diagnostic issues',len(aux),'first divergences',len(split))
print('Exploratory only. Incomplete D coverage and H48 exclusions may bias results. No code execution of solutions, no GPU.')



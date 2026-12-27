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


import os,time,traceback
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
D=B/'dream_h23_lcb_v6_175_k4v4_24576_v1'
M=['qumix_k4v4','dllm_kvq_k4v4']
A=['bf16']+[m+'_'+a for m in M for a in ('control','h17')]
def dump(name,x):
    (O/name).write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
for name in ['plan.json','protocol.json','pilot.py','engine.py','h21_routes.csv','summary.txt','h21_frozen.json']:
    if (D/name).is_file():shutil.copyfile(D/name,O/('source_'+name))
plan=read(O/'source_plan.json')
proto=read(O/'source_protocol.json')
sig=sha((O/'source_protocol.json').read_bytes())
assert proto['sha']['plan.json']==sha((O/'source_plan.json').read_bytes())
assert (proto['cap'],proto['block'],proto['threshold'])==(24576,32,.9)
assert set(map(int,plan))==set(range(1,176))
stamp=time.strftime('%FT%TZ',time.gmtime())
names={f.name for f in D.iterdir() if f.is_file()}
jobs=[];missing=[];bad=[];data={}
for i in sorted(map(int,plan)):
    for a in A:
        key=f'{i}_{a}';p=plan[str(i)]
        row=dict(key=key,id=i,question_id=p['question_id'],difficulty=p['difficulty'],arm=a,
                 result=key+'.json',trace=key+'.jsonl.gz')
        if row['result'] in names:jobs.append(row)
        else:missing.append(dict(row,trace_only=int(row['trace'] in names)))
save('missing',missing)
dump('snapshot.json',dict(utc=stamp,source=str(D),protocol=sig,jobs=jobs))
print('H42 CPU',stamp,'ready JSON',len(jobs),'pending',len(missing),'of 875',flush=True)
with gzip.open(O/'states.jsonl.gz','wt',encoding='utf8') as out:
    for j,row in enumerate(jobs,1):
        try:
            raw=(D/row['result']).read_bytes();d=json.loads(raw)
            blob=(D/row['trace']).read_bytes();t=d['token_ids']
            assert (d['id'],d['arm'],d['sig'])==(row['id'],row['arm'],sig),'identity/protocol'
            assert len(t)==d['length']<=24576 and len(t)>0 and d['passes']>0,'length'
            assert sha(blob)==d['trace_sha'],'trace SHA256'
            r,x=analyze(t,len(t),blob,d)
            kind={'replay':'replay','cap':'reuse','no_alarm':'reuse','no_candidate':'reuse'}.get(r['action'],'review')
            if kind=='replay' and not (0<=r['position']<r['limit']):kind='review'
            v=dict(**row,**r,decision=kind,terminal_repeat=int(bool(r['terminal'])),
                   alarm_nonterminal=int(r['alarm'] and not r['terminal']),
                   result_sha=sha(raw),trace_sha=d['trace_sha'],checks=d['checks'],swaps=d['changed'],nfe=d['nfe'])
            if x is not None:out.write(json.dumps(dict(metadata=v,state=x))+'\n')
            data[row['id'],row['arm']]=v
        except Exception as e:
            bad.append(dict(row,error=repr(e),detail=traceback.format_exc()))
            if len(bad)<=3:print('INVALID',row['key'],repr(e))
        if j%50==0 or j==len(jobs):print('Scanned',j,'/',len(jobs),'invalid',len(bad),flush=True)
rows=list(data.values())
save('all',rows);save('errors',bad)
for k in ['reuse','review','replay']:save(k,[r for r in rows if r['decision']==k])
todo=[r for r in rows if r['decision']=='replay']
dump('replay_plan.json',dict(source=str(D),protocol=sig,cap_including_discarded=24576,policy='H34-D',jobs=todo))
assert len(rows)+len(missing)+len(bad)==875
full=[i for i in range(1,176) if all((i,a) in data for a in A)]
groups={a:[a] for a in A}
groups.update(H17=[a for a in A if a.endswith('_h17')],control=[a for a in A if a.endswith('_control')],ALL=A)
stats=[]
print('Verified',len(rows),'invalid',len(bad),'pending',len(missing),'complete questions',len(full))
for name,arms in groups.items():
    for level in ['all']+sorted({r['difficulty'] for r in rows}):
        rr=[r for r in rows if r['arm'] in arms and (level=='all' or r['difficulty']==level)]
        c=Counter(r['decision'] for r in rr)
        st=dict(group=name,difficulty=level,n=len(rr),terminal=sum(r['terminal_repeat'] for r in rr),
                alarms=sum(r['alarm'] for r in rr),alarm_nonterminal=sum(r['alarm_nonterminal'] for r in rr),
                terminal_no_alarm=sum(r['terminal_repeat'] and not r['alarm'] for r in rr),
                reuse=c['reuse'],review=c['review'],replay=c['replay'],
                replay_ids=len({r['id'] for r in rr if r['decision']=='replay'}))
        stats.append(st)
        if level=='all':print(name,' '.join(f'{k}={v}' for k,v in list(st.items())[2:]))
save('summary',stats)
routes=[];f=O/'source_h21_routes.csv'
if f.exists():
    for x in records(f):
        i=int(x['id']);m=x['mode'];a=x['selected']
        if m in M and a in (m+'_control',m+'_h17') and (i,a) in data:
            routes.append(dict(id=i,mode=m,selected=a,decision=data[i,a]['decision'],parent=data[i,a]['key']))
save('h21_links',routes)
print('H21 references',len(routes),'extra beyond ALL 0')
print('H17 + D additional generations',sum(r['arm'].endswith('_h17') for r in todo))
print('ALL five arms additional generations',len(todo))
print('Decision counts',dict(Counter(r['action'] for r in rows)))
print('Counts cover verified snapshot only. Review and invalid rows excluded. No GPU or candidate execution. No pass@1.')
(O/'README.txt').write_text("""H42 offline. Snapshot by completed H23 JSON file names. Source files retained in place. SHA256 in all.csv.
H34-D: first observed exact suffix >=max(256,3*period), period <=256. Terminal diagnostic uses max(64,3*period).
Single rollback from aligned trigger, 24576 total incl discarded. Candidate priorities and far fallback in analysis.py.
Offsets zero-based, first pass one-based. terminal is period, zero if absent. Alarm without terminal repeat is a risk proxy.
replay.csv counts one new continuation per eligible parent. H21 aliases parents. Missing or invalid parents and review are excluded.
No tests, correctness estimates or replay. FINISHED indicates audit packaging, not H23 completion.
""",encoding='utf8')



import csv,json,gzip,hashlib,sys,io,zipfile,shutil,traceback
from pathlib import Path
from collections import defaultdict,Counter,deque
O=Path(__file__).resolve().parent
B=Path.cwd()
BF=B/'dream_aime89_native_bf16_arithmetic_v1'
Q=B/'dream_aime90_bf_rank_k4v4_v1'
U=B/'dream_omni30_k4v4_h17_h21_24576_v1'
E=B/'dream_aime90_extend_16384_to_24576_v1'
H=B/'dream_h17_recent32_margin01_24576_v1'
D=B/'dream_h34_rewind_24576_v1'
modes={'bf16':'bf16','qumix_k4v4':'qm4','dllm_kvq_k4v4':'kv4'}
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda f:json.loads(f.read_bytes())
def grade(x):
    return {'0':0,'1':1,'True':1,'False':0}.get(str(x))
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
    assert len(seen)==n and j==d.get('passes',j) and not swaps,(len(seen),n,j,swaps)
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

def analyze_file(ds,i,m,f,grades):
    key=f'{ds}_{i}_{m}';raw=f.read_bytes();d=json.loads(raw)
    g=f.with_suffix('.jsonl.gz');blob=g.read_bytes();digest=sha(blob)
    assert digest==d.get('trace_sha',d.get('trace_sha256',digest))
    t=d['token_ids'];n=len(t);assert 0<n<=24576 and n==d.get('length',n) and int(d.get('id',i))==i
    y=grade(d.get('correct'));status='aime';extra=None
    if ds=='aime':
        if n==16384:
            extra=E/modes[m]/f'item_{i}.json'
            ext=read(extra);u=ext['token_ids']
            assert n<len(u)<=24576 and u[:n]==t,'extension prefix mismatch'
            t=u;y=grade(ext.get('correct'))
    else:
        v=grades[i,d['arm']]
        assert v['trace_sha']==digest
        y=grade(v['correct']);status=v['grade_status']
    r,x=analyze(t,n,blob,d)
    r.update(key=key,ds=ds,id=i,mode=m,correct=y,grade_status=status,file=str(f.relative_to(B)),
             json_sha=sha(raw),trace_sha=digest,extension=str(extra.relative_to(B)) if extra else '',
             extension_sha=sha(extra.read_bytes()) if extra else '',pilot=int(ds=='aime' and i==62),
             matched_h17=int(ds=='omni' or (m!='bf16' and (H/f'{i}_{m}.json').exists()) or
             (m=='bf16' and (H/f'{i}_qumix_k4v4.json').exists())))
    pending=r['action'] in ('recover_pass','budget_check','replay')
    r.update(fp=int(r['alarm'] and not r['terminal']),miss=int(not r['alarm'] and bool(r['terminal'])),
             risk=int(pending and y==1),pending=int(pending),after=None if pending else y)
    if r['alarm'] or r['terminal']:
        base=O/'flagged'/key;base.mkdir(parents=True,exist_ok=True)
        (base/'control.json').write_bytes(raw);(base/'control.jsonl.gz').write_bytes(blob)
        if extra:shutil.copyfile(extra,base/'extended.json')
        if x:(base/'pass.json').write_text(json.dumps(x,sort_keys=True))
    return r

def main():
    grades={(int(x['id']),x['arm']):x for x in records(U/'per_id.csv')}
    for f in [U/'per_id.csv',U/'plan.json',D/'per_id.csv',D/'h34.py',H/'summary.txt']:
        if f.is_file():shutil.copyfile(f,O/(f.parent.name+'_'+f.name))
    work=[];rows=[];bad=[]
    for ds in ['aime','omni']:
        for m in modes:
            root=U if ds=='omni' else BF if m=='bf16' else Q
            tail='_'+m+('' if ds=='omni' and m=='bf16' else '_control')+'.json'
            found={int(f.name[:-len(tail)]):f for f in root.glob('*'+tail) if f.name[:-len(tail)].isdigit()}
            expected=(set(range(60,90))|set(range(2005,2065))) if ds=='aime' else set(map(int,read(U/'plan.json')))
            if ds=='aime' and m=='bf16':expected.discard(62)
            print(ds,m,'files',len(found),'missing',sorted(expected-set(found)))
            for i in sorted(expected|set(found)):work.append((ds,i,m,root/(str(i)+tail)))
    for j,(ds,i,m,f) in enumerate(work,1):
        try:
            r=analyze_file(ds,i,m,f,grades)
            rows.append(r)
            if r['alarm']:print(r['key'],r['action'],'end',r['detected'],'position',r.get('position'),'correct',r['correct'])
        except Exception as e:
            bad.append(dict(file=str(f),error=repr(e),details=traceback.format_exc()))
            print('CHECK FAILED',f,repr(e))
        if j%20==0:print('Checked',j,'/',len(work))
    save('errors',bad);save('all',rows)
    for name,pred in [('false_alarms',lambda r:r['fp']),('correct_at_risk',lambda r:r['risk']),
                       ('missed',lambda r:r['miss']),('needs_gpu',lambda r:r['pending']),
                       ('reusable',lambda r:not r['pending']),('review',lambda r:r['correct'] is None or r['grade_status'] in ['manual','unparsed']),
                       ('pilot',lambda r:r['pilot']),('suffix_missing',lambda r:r['suffix_missing'])]:
        save(name,[x for x in rows if pred(x)])
    summary=[]
    for subset in ['all_saved','paired_AIME89','matched_H17','pilot_62']:
        for ds in ['aime','omni']:
            for m in modes:
                a=[r for r in rows if r['ds']==ds and r['mode']==m and (subset=='all_saved' or
                   (subset=='paired_AIME89' and ds=='aime' and not r['pilot']) or (r['matched_h17'] and subset=='matched_H17' and not r['pilot']) or (subset=='pilot_62' and r['pilot']))]
                if not a:continue
                count=lambda k:sum(bool(x[k]) for x in a)
                c=Counter(x['action'] for x in a)
                low=sum(x['after']==1 for x in a)
                s=dict(subset=subset,ds=ds,mode=m,n=len(a),correct=count('correct'),ungraded=sum(x['correct'] is None for x in a),
                    terminal=count('terminal'),alarms=count('alarm'),fp=count('fp'),nonterminal=len(a)-count('terminal'),
                    missed=count('miss'),at_risk=count('risk'),replay=c['replay'],recover=c['recover_pass'],budget_check=c['budget_check'],
                    reuse=len(a)-count('pending'),min_correct=low,max_correct=low+sum(x['after'] is None for x in a))
                summary.append(s)
                print(subset,ds,m,'n',len(a),'correct',s['correct'],'ungraded',s['ungraded'],'cycles',s['terminal'],'alarms',s['alarms'],
                    'FP',s['fp'],'/',s['nonterminal'],'miss',s['missed'],'risk',s['at_risk'],'reuse',s['reuse'],'replay',s['replay'],'recover',s['recover'])
    save('summary',summary)
    idx={(r['ds'],r['id'],r['mode']):r for r in rows}
    pairs=[]
    for ds,i in sorted({(x['ds'],x['id']) for x in rows}):
        rr=dict(ds=ds,id=i)
        for m in modes:
            v=idx.get((ds,i,m),{})
            for k in ['correct','length','terminal','alarm','action','position','risk','matched_h17']:
                rr[m+'_'+k]=v.get(k)
        pairs.append(rr)
    save('paired_by_id',pairs)
    print('Verified',len(rows),'/',len(work),'errors',len(bad))
    for label,v in [('all',rows),('main',[r for r in rows if r['matched_h17'] and not r['pilot']])]:
        print(label,'actions',dict(Counter(x['action'] for x in v)))
        print('Correct at risk',[x['key'] for x in v if x['risk']])
        print('Need pass recovery',[x['key'] for x in v if x['action']=='recover_pass'])
    print('H34-D outcomes on H17 cannot be used for native BF16 or K4/V4 continuations.')
    print('FP = alarm without terminal repeat. Risk is not a measured loss. No GPU or new predictions.')
    print('PARTIAL - see errors.csv' if bad else 'COMPLETE')
if __name__=='__main__':main()

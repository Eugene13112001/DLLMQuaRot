import csv,json,gzip,hashlib,sys,shutil,subprocess,io,zipfile
from pathlib import Path
from collections import defaultdict
O=Path(__file__).resolve().parent
H=Path('dream_h17_recent32_margin01_24576_v1')
U=Path('dream_omni30_k4v4_h17_h21_24576_v1')
A=Path('dream_h24a_qumix015_24576_v1')
D=Path('dream_h34_rewind_24576_v1')
V=Path('omni_math_cpu_v1/run_20261220_082447_ksOEgB/venv/bin/python')
Q='qumix_k4v4'
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda f:json.loads(f.read_bytes())
def csvout(name,rows):
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['key'])
        w.writeheader();w.writerows(rows)
def detect(x):
    # First fully observed suffix, then shortest matching period. Zero-based, end exclusive.
    for end in range(256,len(x)+1):
        for period in range(1,min(256,end//3)+1):
            if x[end-1]!=x[end-period-1]:continue
            lo=end-max(256,3*period)
            if x[lo:end-period]==x[lo+period:end]:
                while lo and x[lo-1]==x[lo+period-1]:lo-=1
                return lo,end,period
    return None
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
def audit(t,blob):
    match=detect(t)
    seen={};hist=[];swaps=0
    onset,end,k=match or (len(t),len(t),0)
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        for j,line in enumerate(stream,1):
            x=json.loads(line);b=x['block']
            if j==1:
                off=b
                floor=lambda v:off+32*((v-off)//32)
                trigger=min(len(t),floor(end-1)+32) if match else len(t)
            if match and b<trigger:hist.append(x)
            swaps+=x['chosen']!=x['q']
            for v in x['chosen']:
                assert b+v>=0 and b+v not in seen
                seen[b+v]=x['tokens'][x['hidden'].index(v)]
    assert all(seen.get(i)==v for i,v in enumerate(t))
    active=bool(match and trigger<24576)
    rb=max(0,floor(onset)-64) if active else trigger
    limit=24576-(trigger-rb)
    if active:limit-=limit%32
    first=target(hist,rb,onset,trigger) if active else 0
    r=dict(length=len(t),passes=j,swaps=swaps,terminal=terminal(t),alarm=int(bool(match)),onset=onset,detected=end,period=k,
           trigger=trigger,remaining_original=len(t)-trigger,last_block_alarm=int(bool(match) and trigger==len(t)),rollback=rb,limit=limit,first=first,edit=int(bool(first)),
           reason='edit' if first else 'no_trigger' if not match else 'budget_exhausted' if not active else 'no_eligible_pass')
    if first:
        x=hist[first-1];b=x['block'];v=x['chosen'][0];order=candidates(x)
        alt=[k for k in order if k!=v];far=[k for k in alt if abs(k-v)>=17]
        pick=far[0] if far else min(alt,key=lambda k:(-abs(k-v),order.index(k)))
        assert b<limit and pick!=v
        r.update(position=b+pick,old_position=b+v,distance=abs(pick-v),fallback=int(not far),rank=1+order.index(pick),
                 state_sha=sha(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()))
    return r
def main():
    archive=D/'h34.zip'
    assert sha(archive.read_bytes())=='4aa1a0a8fa29f2d2eaccc9735c12b72d36510480b39240b4a7a021fc2e5c8f76'
    z=zipfile.ZipFile(archive)
    assert z.testzip() is None
    grades={(int(x['id']),x['arm']):x for x in csv.DictReader((U/'per_id.csv').open(encoding='utf-8-sig'))}
    plan=read(U/'plan.json')
    for f in [U/'per_id.csv',U/'plan.json',D/'judge.py',D/'summary.txt',D/'per_id.csv',A/'summary.txt',A/'per_id.csv',A/'run.py']:
        if f.is_file():shutil.copyfile(f,O/(f.parent.name+'_'+f.name))
    work=[];missing=[];rows=[];verified=set()
    for ds,root,n in [('aime',H,83),('omni',U,30)]:
        for m in [Q,'dllm_kvq_k4v4']:
            end='_'+m+('_h17' if ds=='omni' else '')+'.json'
            found={int(f.name[:-len(end)]):f for f in root.glob('*'+end) if f.name[:-len(end)].isdigit()}
            assert len(found)==n,(ds,m,len(found))
            for i,f in sorted(found.items()):
                work.append(('H17',ds,m,i,f))
                if m==Q:
                    g=A/ds/f'{i}_{m}_h24a.json'
                    if not g.exists():
                        alt=list((A/ds).glob(str(i)+'_*.json'))
                        if len(alt)==1:g=alt[0]
                    if g.is_file() and g.with_suffix('.jsonl.gz').is_file():work.append(('H24A',ds,m,i,g))
                    else:missing.append(dict(ds=ds,id=i,file=str(g)))
    csvout('missing_h24.csv',missing)
    print('Snapshot',len(work),'H24-A pending',len(missing),[x['id'] for x in missing])
    for arm,ds,m,i,f in work:
        key=f'{ds}_{i}_{m}';raw=f.read_bytes();d=json.loads(raw);t=d['token_ids']
        blob=f.with_suffix('.jsonl.gz').read_bytes()
        assert sha(blob)==d['trace_sha'] and int(d['id'])==i and 0<len(t)==d['length']<=24576,f
        r=audit(t,blob)
        assert r['passes']==d.get('passes',r['passes']),f
        if arm=='H24A':assert d.get('margin_threshold',.015)==.015,f
        if ds=='aime':y=int(d['correct']);status='aime'
        elif arm=='H17':
            v=grades[i,m+'_h17'];assert v['trace_sha']==d['trace_sha']
            y=int(v['correct']);status=v['grade_status']
        else:
            p=plan[str(i)]
            if isinstance(d.get('raw_text'),str) and V.is_file():
                _,y,status=json.loads(subprocess.check_output([str(V),'-I',str(D/'judge.py'),'grade'],
                    input=json.dumps([p['prompt'],d['raw_text'],p['gold']]).encode(),timeout=90))
            elif str(d.get('correct')) in ['True','False','0','1']:
                y=int(d['correct']);status='saved'
            else:y=None;status='ungraded'
        tail=bool(r['terminal']);edit=bool(r['edit'])
        r.update(key=key,arm=arm,ds=ds,mode=m,id=i,file=str(f),source_sha=sha(raw),trace_sha=sha(blob),
                 correct=y,grade_status=status,false_alarm=int(r['alarm'] and not tail),false_edit=int(edit and not tail),
                 at_risk=int(edit and y==1),after=None,evidence='unknown' if edit else 'unchanged')
        if not edit:r['after']=y
        if arm=='H17' and tail:
            stem=key+'_D';a=json.loads(z.read(stem+'.json'))
            assert sha(z.read(stem+'.jsonl.gz'))==a['trace_sha']
            for k in ['source_sha','first','trigger','limit','rollback','onset','period','detected','position','old_position','state_sha']:
                assert a.get(k)==r.get(k),(key,k,a.get(k),r.get(k))
            r.update(after=int(a['correct']),evidence='verified_H34D',after_terminal=a['terminal'],branch_sha=a['trace_sha'])
            verified.add(key)
        rows.append(r)
        if edit or r['alarm'] or tail:
            dest=O/'flagged'/arm;dest.mkdir(exist_ok=True,parents=True)
            (dest/(key+'.json')).write_bytes(raw);(dest/(key+'.jsonl.gz')).write_bytes(blob)
        if len(rows)%20==0:print('Verified',len(rows),'/',len(work))
    csvout('all.csv',rows)
    assert len(verified)==19 and sum(x['after'] for x in rows if x['evidence']=='verified_H34D')==7
    print('Verified all 19 H34-D choices and 7 correct outcomes')
    for name,pred in [('false_alarms',lambda r:r['false_alarm']),('last_block',lambda r:r['last_block_alarm']),('at_risk',lambda r:r['at_risk']),
                      ('needs_replay',lambda r:r['edit'] and r['after'] is None),
                      ('missed_terminal',lambda r:r['terminal'] and not r['edit']),
                      ('review',lambda r:r['correct'] is None or r['grade_status'] in ['manual','unparsed'])]:
        csvout(name+'.csv',[r for r in rows if pred(r)])
    groups=defaultdict(list);stats=[]
    for r in rows:
        groups[r['arm'],r['ds'],r['mode']].append(r)
        groups[r['arm'],'all','all'].append(r)
    for (arm,ds,m),v in groups.items():
        ids=lambda k:[x['key'] for x in v if x[k]]
        neg=sum(not x['terminal'] for x in v)
        known=sum(x['after']==1 for x in v);unknown=sum(x['after'] is None for x in v)
        s=dict(arm=arm,ds=ds,mode=m,n=len(v),nonterminal=neg,terminal=len(v)-neg,alarms=len(ids('alarm')),
               false_alarms=len(ids('false_alarm')),edits=len(ids('edit')),false_edits=len(ids('false_edit')),
               correct=sum(x['correct']==1 for x in v),ungraded=sum(x['correct'] is None for x in v),
               risk=len(ids('at_risk')),unknown_after=unknown,min_correct=known,max_correct=known+unknown)
        stats.append(s);print(arm,ds,m,'n',len(v),'terminal',s['terminal'],'alarms',s['alarms'],'edits',s['edits'])
        print('  FP alarms / nonterminal',s['false_alarms'],'/',neg,'FP edits',s['false_edits'],'correct at risk',s['risk'],'/',s['correct'])
        print('  Before',s['correct'],'ungraded',s['ungraded'],'after bounds',known,known+unknown,'unknown',unknown)
        if ds!='all':
            print('  Last block alarms',ids('last_block_alarm'))
            print('  FP IDs',ids('false_alarm'),'correct at risk',ids('at_risk'))
            print('  New replay needed',[x['id'] for x in v if x['edit'] and x['after'] is None])
    csvout('summary.csv',stats)
    print('FP proxy: detected but no terminal repeat. Correct at risk is not proven harm.')
    print('H24-A is QuMix only. No H17 branch transferred to H24-A. One rewind, shared cap 24576.')
    print('Bounds use saved/automatic grading. No new generations.')
if __name__=='__main__':main()

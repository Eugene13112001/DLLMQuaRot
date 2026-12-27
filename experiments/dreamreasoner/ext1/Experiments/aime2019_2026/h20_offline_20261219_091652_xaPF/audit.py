import csv,json,gzip,hashlib,sys,zipfile
from pathlib import Path
from collections import Counter
O=Path(__file__).resolve().parent
H=Path('dream_h17_recent32_margin01_24576_v1')
R=Path('dream_aime90_bf_rank_k4v4_v1')
W=Path('dream_h20_h17_split4096_24576_v1')
M=['qumix_k4v4','dllm_kvq_k4v4']
I=sorted((set(range(60,90))|set(range(2005,2065)))-{60,61,62,2005,2006,2035,2036})
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(name,rows):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def scan(f,d,full):
    seen={};sw=[0,0];checks=[0,0];first=None;last=None
    with gzip.open(f,'rt') as stream:
        for j,line in enumerate(stream,1):
            x=json.loads(line)
            if full:
                b,q,k,h,t,pr=[x[a] for a in ('block','q','chosen','hidden','tokens','probs')]
            else:b,_,q,_,k,h,t,pr=x[:8]
            n=len(seen);a=int(n>=4096)
            assert len(k)==len(q)>0 and set(k+q)<=set(h)
            gate=b>=32 and len(q)==1 and len(h)>1 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02
            checks[a]+=int(gate)
            if full:assert gate==('local' in x)
            if q!=k:
                assert full and gate
                sw[a]+=1
                if first is None:first=n
                last=n
            for z in k:
                assert b+z>=0 and b+z not in seen
                seen[b+z]=t[h.index(z)]
    assert len(d['token_ids'])==d['length'] and all(seen.get(z)==v for z,v in enumerate(d['token_ids'])),f
    if full:assert (sum(sw),sum(checks),j)==(d['changed'],d['checks'],d['passes']),f
    return sw,checks,first,last,len(seen)
if __name__=='__main__':
    assert (H/'FINISHED').exists()
    rows=[];plan=[];counts=Counter()
    existing={x.name for x in W.glob('[0-9]*.json')}
    for m in M:
        for i in I:
            stem=f'{i}_{m}'
            f=H/(stem+'.json');d=read(f);tr=f.with_suffix('.jsonl.gz')
            cf=R/(stem+'_control.json');c=read(cf);ct=cf.with_suffix('.jsonl.gz')
            assert (d['id'],d['mode'],d['budget'])==(i,m,24576)
            assert (c['id'],c['mode'],c['name'])==(i,m,'control')
            assert sha(tr)==d['trace_sha'] and c['length']==d['control_length_16k']
            assert c['correct']==d['control_16k'] and d['correct']==(d['pred'] in d['gold'])
            sw,ch,first,last,n=scan(tr,d,True)
            _,cc,_,_,cn=scan(ct,c,False)
            complete=c['length']<16384
            if complete:assert c['correct']==d['control']
            status=('fixed' if d['correct'] else 'spoiled') if d['correct']!=d['control'] else ('both_right' if d['correct'] else 'both_wrong')
            rows.append(dict(id=i,mode=m,outcome=status,control=d['control'],h17=int(d['correct']),length=d['length'],early_swaps=sw[0],late_swaps=sw[1],early_checks=ch[0],late_checks=ch[1],first_before=first,last_before=last,control_complete=complete,control_late_candidates=cc[1],trace_sha=d['trace_sha']))
            for arm in ['early','late']:
                reason='';ref=None
                if arm=='early' and not sw[1]:reason='no_late_swaps';ref=f
                if arm=='late':
                    if not sw[0]:reason='no_early_swaps';ref=f
                    elif complete and not cc[1]:reason='no_late_opportunity';ref=cf
                dest=W/f'{stem}_{arm}.json'
                done=dest.name in existing
                if done:
                    v=read(dest)
                    assert (v['id'],v['mode'],v['arm'],v['budget'],v['split'])==(i,m,arm,24576,4096)
                    assert sha(dest.with_suffix('.jsonl.gz'))==v['trace_sha']
                    if ref:assert v['token_ids']==read(ref)['token_ids'],dest
                action='done' if done else ('reuse' if ref else 'run')
                plan.append(dict(id=i,mode=m,arm=arm,action=action,reason=reason,reference=str(ref or ''),expected_correct=int((d if ref==f else c)['correct']) if ref else '',file=str(dest),source_trace=str(ref.with_suffix('.jsonl.gz')) if ref else '',reference_nfe=read(ref)['nfe'] if ref else ''))
                counts[m,arm,action]+=1
        print(m,'verified',len(rows),flush=True)
    assert len(rows)==166 and len(plan)==332
    save('per_id.csv',rows);save('plan.csv',plan)
    for action in ['run','reuse','done']:
        with (O/(action+'.json')).open('w') as stream:
            json.dump([x for x in plan if x['action']==action],stream,indent=2)
    for m in M:
        print('\n',m)
        for arm in ['early','late']:
            g=[x for x in plan if x['mode']==m and x['arm']==arm]
            print(arm,'of',len(g),'deducible',sum(bool(x['reason']) for x in g),dict(Counter(x['action'] for x in g)))
        for s in ['fixed','spoiled','both_right','both_wrong']:
            g=[x for x in rows if x['mode']==m and x['outcome']==s]
            print(s,len(g),'early only / late only / both / none',*[sum((bool(x['early_swaps']),bool(x['late_swaps']))==a for x in g) for a in [(1,0),(0,1),(1,1),(0,0)]])
    print('\nDeducible out of 332:',sum(bool(x['reason']) for x in plan))
    print('Already saved:',sum(x['action']=='done' for x in plan))
    print('Can skip among unsaved:',sum(x['action']=='reuse' for x in plan))
    print('Need new generation:',sum(x['action']=='run' for x in plan))
    print('Avoidable native NFE (not GPU hours):',sum(x['reference_nfe'] for x in plan if x['action']=='reuse'))
    print('Rules:',dict(Counter(x['reason'] for x in plan if x['reason'])))

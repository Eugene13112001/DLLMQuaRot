import csv,gzip,json,hashlib,zipfile,sys,re
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
O=Path(__file__).resolve().parent
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    with (O/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def runs(t):
    x=np.asarray(t);out=[];end=-1;found=[]
    for p in range(1,min(256,len(t)//3)+1):
        m=x[p:]==x[:-p]
        z=np.flatnonzero(np.diff(m,prepend=False,append=False))
        for a,b in zip(z[::2],z[1::2]):
            if b-a+p>=max(64,3*p): found.append((int(a),int(b+p),p))
    for a,b,p in sorted(found,key=lambda r:(r[0],-r[1],r[2])):
        if b>end:out.append((a,b,p));end=b
    return out
assert runs([1,2]*32)==[(0,64,2)] and not runs([1]*63)
def decode(g,t,d):
    blocks=defaultdict(list);seen=set();n=0
    with gzip.open(g,'rt') as f:
        for n,line in enumerate(f,1):
            x=json.loads(line)
            if isinstance(x,list):
                b,_,q,_,ch,h,u,pr=x[:8];v=None
            else:
                b,q,ch,h,u,pr=[x[k] for k in ('block','q','chosen','hidden','tokens','probs')]
                v=x.get('committed')
            assert ch and len(h)==len(u)==len(pr) and set(ch)<=set(h)
            for j,k in enumerate(ch):
                i=b+k
                if i>=len(t):continue
                assert i>=0 and i not in seen and t[i]==(v[j] if v is not None else u[h.index(k)]),(n,i)
                seen.add(i)
            blocks[b].append((len(ch),int(max(pr)<.9),int(set(q)!=set(ch))))
    assert len(seen)==len(t) and n==d.get('passes',n),(len(seen),len(t),n)
    out=[]
    for b,a in sorted(blocks.items()):
        if b<0 or b+32>len(t):continue
        assert sum(z[0] for z in a)==32
        hist={tuple(t[i:i+4]) for i in range(max(0,b-512),b-3)}
        rep=sum(tuple(t[i:i+4]) in hist for i in range(b,b+29))/29
        out.append(dict(b=b,width=32/len(a),forced=mean(z[1] for z in a),repeat4=rep,swaps=sum(z[2] for z in a)))
    return out
R=[];E=[];W=[];bad=[];data={};inventory=[]
roots=sorted(p for p in Path('.').glob('dream_*') if p.is_dir() and ('24576' in p.name or '24k' in p.name.lower()))
roots += [Path('dream_aime89_native_bf16_arithmetic_v1'),Path('dream_aime90_bf_rank_k4v4_v1')]
ext={}
for f in Path('dream_aime90_extend_16384_to_24576_v1').glob('*/*.json'):
    try:
        d=json.loads(f.read_bytes());t=d['token_ids']
        if len(t)>=16384:ext.setdefault(tuple(t[:128]),[]).append((f,t,d.get('correct')))
    except Exception as ex:bad.append(dict(file=str(f),error=repr(ex)))
for root in roots:
    old=root in roots[-2:]
    files=sorted(root.rglob('*.jsonl.gz'))
    inventory.append(dict(root=root,n=len(files)))
    print(root,len(files))
    for g in files:
        f=g.with_name(g.name[:-4])
        try:
            if old and not f.stem.endswith('_control'):continue
            if re.search(r'quarantine|mismatch|invalid|backup|failed',str(g),re.I):raise ValueError('noncanonical')
            raw=f.read_bytes();d=json.loads(raw);t=d['token_ids'];L=len(t)
            assert 0<L<=24576 and L==d.get('length',L)
            ds='omni' if 'omni' in str(g) else 'lcb' if 'lcb' in str(g) else 'math500' if 'math500' in str(g) else 'aime'
            i=str(d.get('id',f.stem.split('_')[0]))
            mode=next((m for m in ['dllm_kvq_k4v4','qumix_k4v4','bf16'] if m in f.stem),str(d.get('mode','unknown')))
            arm='control' if old else 'h17' if 'dream_h17_' in str(root) else str(d.get('arm') or d.get('name') or f.stem)
            arm=arm.removeprefix(mode+'_')
            if arm=='bf16':arm='control'
            if 'dream_h19_' in str(root):arm='h19_'+arm
            if ds=='aime' and i=='62':arm='pilot_'+arm
            if not old:assert int(d.get('budget',d.get('max_new_tokens',24576)))==24576
            key=(ds,i,mode,arm)
            digest=sha(g)
            assert digest==d.get('trace_sha',d.get('trace_sha256',digest))
            B=decode(g,t,d)
            source='24k';correct=d.get('correct');extra=''
            if old:
                source='short_native'
                if L>=16384:
                    matches=[x for x in ext.get(tuple(t[:128]),[]) if x[1][:L]==t and L<len(x[1])<=24576]
                    if len(matches)!=1:raise ValueError('unresolved 16K prefix')
                    path,t,correct=matches[0];source='extended_tokens';extra=str(path)
            assert key not in data,('duplicate',key)
            ev=runs(t)
            tag=dict(ds=ds,id=i,mode=mode,arm=arm)
            typ='terminal' if any(b==len(t) for a,b,p in ev) else 'temporary' if ev else 'none'
            row=dict(**tag,length=len(t),trace_length=L,extension=extra,kind=typ,events=len(ev),correct=correct,cap=int(len(t)==24576),source=source,file=str(f),json_sha=hashlib.sha256(raw).hexdigest(),trace_sha=digest)
            data[key]=(row,B);R.append(row)
            for j,(a,b,p) in enumerate(ev):
                e=dict(**tag,event=j,start=a,end=b,period=p,span=b-a,after=len(t)-b,terminal=int(b==len(t)),cycle_ids=json.dumps(t[a:a+p]))
                E.append(e)
            if len(R)%50==0:print('Verified',len(R))
        except Exception as ex:bad.append(dict(file=str(g),error=repr(ex)))
save('inventory',inventory);save('excluded',bad);save('traces',R);save('events',E)
assert R,'No verified traces'
with gzip.open(O/'blocks.csv.gz','wt',newline='') as f:
    w=csv.writer(f);w.writerow('ds id mode arm b width forced repeat4 swaps'.split())
    for key,(_,B) in data.items():
        for z in B:w.writerow([*key,*z.values()])
metrics=['width','forced','repeat4','swaps']
def avg(B):return {k:mean(x[k] for x in B) for k in metrics}
def subset(B,a,l,h):
    pre=[z for z in B if z['b']+32<=a]
    return pre[len(pre)-h:len(pre)-l+1] if len(pre)>=h else []
for e in E:
    ds,i,m,arm=[e[k] for k in ('ds','id','mode','arm')]
    row,B=data[ds,i,m,arm];a=e['start']
    for l,h in [(11,20),(4,10),(1,3),(1,1),(0,3)]:
        if a>row['trace_length']:continue
        v=subset(B,a,l,h) if l else [z for z in B if a<=z['b'] and z['b']+32<=e['end']][:3]
        if len(v)!=(h-l+1 if l else 3):continue
        r=dict(**{k:e[k] for k in ('ds','id','mode','arm','event','start','terminal')},kind=row['kind'],window=f'{l}-{h}' if l else 'inside',**avg(v))
        if l:
            controls=[]
            for (s,j,q,u),(other,C) in data.items():
                if (s,q,u)==(ds,m,arm) and other['kind']=='none' and other['trace_length']>=a:
                    c=subset(C,a,l,h)
                    if c:controls.append(avg(c))
            r['controls']=len(controls)
            if controls:
                for k,vv in avg(controls).items():r['ref_'+k]=vv
        W.append(r)
save('windows',W)
pairs=[]
for (s,i,m,u),(r,B) in data.items():
    if u=='control' or (s,i,m,'control') not in data:continue
    c,C=data[s,i,m,'control']
    pairs.append(dict(ds=s,id=i,mode=m,arm=u,base=c['kind'],new=r['kind'],base_ok=c['correct'],new_ok=r['correct'],base_length=c['length'],new_length=r['length']))
save('pairs',pairs)
S=[]
for ds,m,u in sorted({(x['ds'],x['mode'],x['arm']) for x in R}):
    def group(x):return (x['ds'],x['mode'],x['arm'])==(ds,m,u)
    a=list(filter(group,R));p=list(filter(group,pairs))
    print(ds,m,u,len(a),dict(Counter(x['kind'] for x in a)),'paired',len(p),'terminal removed/added',sum(x['base']=='terminal' and x['new']!='terminal' for x in p),sum(x['base']!='terminal' and x['new']=='terminal' for x in p))
    for kind in ['terminal','temporary']:
        w={(x['id'],x['window']):x for x in W if group(x) and x['event']==0 and x['kind']==kind}
        for left,right in [('4-10','1-3'),('1-3','inside'),('1-3','control')]:
            t=[(x,x if right=='control' else w[i,right]) for (i,k),x in w.items() if k==left and (('ref_width' in x) if right=='control' else (i,right) in w)]
            if not t:continue
            r=dict(ds=ds,mode=m,arm=u,kind=kind,left=left,right=right,n=len(t))
            for k in metrics:
                x=[a[k] for a,b in t];y=[b[('ref_' if right=='control' else '')+k] for a,b in t]
                r[k+'_left']=mean(x);r[k+'_right']=mean(y);r[k+'_down']=sum(b<a for a,b in zip(x,y))
            S.append(r)
            print(' ',kind,left,right,len(t),round(r['width_left'],3),'->',round(r['width_right'],3))
save('summary',S)
print('Verified',len(R),'events',len(E),'excluded',len(bad),Counter(x['error'] for x in bad).most_common(5))
print('Positions zero-based, end exclusive. First event grouped by eventual suffix. No causal inference.')

"""Read the H144 inventory, including full H35 histories, and the 88 H168 probes. CPU only."""
from pathlib import Path
import os,sys,hashlib,zipfile,io,gzip,re,bisect,itertools
from collections import Counter,defaultdict
import orjson as js
import pandas as pd
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path.cwd()/'out'
O=R/'h169_offline';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
from functools import lru_cache
@lru_cache(None)
def dec(i):
    return v.tok.decode([i],skip_special_tokens=False)
# Reuse the frozen arithmetic filter without executing collection.
import ast
f=R/'h167_offline/collect.py'
a=ast.parse(f.read_text('utf8'))
body=[n for n in a.body if (isinstance(n,ast.FunctionDef) and n.name=='equations') or
      (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='rx')]
assert len(body)==2
exec(compile(ast.Module(body=body,type_ignores=[]),str(f),'exec'))
iv=pd.read_csv(R/'h144_offline/inventory.csv').set_index('key').to_dict('index')
for r in pd.read_csv(R/'h111_offline/coverage.csv').query("src=='H17'").itertuples():
    if r.key not in iv:
        iv[r.key]=dict(uid=r.uid,mode=r.quant,sha=r.trace_sha,src='H17',steps=r.steps,ids_sha=r.uid,platform=r.platform,archive=r.archive,member=r.member)
dl=Path.home()/'Downloads'
def stream():
    legacy={'Rank','Native','H31'}
    for family in ['H35','H115','H82','H64','H84','H123A','H94','H104']:
        want={k for k,r in iv.items() if r['src']==family}
        yield from v.rawstream(want)
    for k,r in iv.items():
        if r['src']=='H17':
            with zipfile.ZipFile(Path.cwd()/'reports/dreamreasoner_run_index'/r['archive']) as z:
                yield k,z.read(r['member'])
    for p in (Path.cwd()/'reports/dreamreasoner_run_index/h28/rawtest').glob('*k4v4_control.jsonl.gz'):
        if p.name.split('.')[0] in iv:yield p.name.split('.')[0],p.read_bytes()
    with zipfile.ZipFile(next(dl.glob('DreamReasoner_H01*/DreamReasoner_data.zip'))) as z:
        with zipfile.ZipFile(io.BytesIO(z.read('Downloads/h31.zip'))) as zz:
            for n in zz.namelist():
                if n.endswith('jsonl.gz') and '/' not in n and n.split('.')[0] in iv:yield n.split('.')[0],zz.read(n)
    for p in dl.glob('dream_aime90*/*.jsonl.gz'):
        if p.name.split('.')[0] in iv:yield p.name.split('.')[0],p.read_bytes()
    for path in sys.argv[1:]:
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                k=Path(n).name.split('.')[0]
                if n.endswith('.jsonl.gz') and k in iv and iv[k]['src'] in legacy:yield k,z.read(n)
seen=set()
probe=zipfile.ZipFile(dl/'H168_diagnostics88.zip')
jobs=js.loads(gzip.decompress((R/'h168_offline/jobs.json.gz').read_bytes()))
assert js.loads(probe.read('inventory.json'))['src']==v.sha((R/'h168_offline/jobs.json.gz').read_bytes())
cases=defaultdict(list)
for a in jobs:cases[a['key'],a['step']].append(a)
def choose(h,p):
    return {i for i,r in zip(h,p) if r>.90} or {h[p.index(max(p))]}
def assess(k,r,ids,steps,force=None):
    text=''.join(map(dec,ids))
    end=list(itertools.accumulate(len(dec(t)) for t in ids))
    expr=defaultdict(list)
    for m,x,op,y,truth,val in equations(text):
        start=bisect.bisect_right(end,m.start())
        pos=bisect.bisect_right(end,m.start(4))
        operands=[i for i in range(start,pos) if 15<=ids[i]<=24]
        if ''.join(str(ids[i]-15) for i in operands)!=str(x)+str(y):continue
        if [15+int(t) for t in str(val)]!=ids[pos:pos+len(str(val))]:continue
        for j,t in enumerate(str(truth)):
            expr[pos+j].append((start,pos,j,f'{x}{op}{y}',val,truth,15+int(t),operands))
    prefix=hashlib.sha256(js.dumps([r['uid'],r['ids_sha']]))
    prev=0
    for n,b,h,t,p,bt,bp,c,ed in steps:
        if b>prev:prefix.update(js.dumps(ids[prev:b])[1:-1]+b',');prev=b
        jx=[(i,u) for i in h for u in expr.get(b+i,())]
        if not jx:continue
        st=v.sha(js.dumps([prefix.hexdigest(),b,[(i,ids[b+i]) for i in range(max(-b,0),32) if i not in h]]))
        q=choose(h,p);bf=choose(h,bp) if bp else set()
        for i,(start,pos,j,eq,val,truth,gold,ops) in jx:
            a=h.index(i);pending=[l-b for l in ops if l-b in h]
            yield dict(key=k,src=r['src'],uid=r['uid'],mode=r['mode'],platform=r['platform'],step=n,block=b,
                    state=st,slot=i,eq=eq,pos=pos,digit=j,result=val,truth=truth,target=gold,shown=ids[b+i],
                    pending=len(pending),masks=len(h),recorded=int(i in c),previous_edits=ed,
                    qt=t[a],qc=p[a],q_now=int(i in q),qh=int(max(p)>.9),q_op=len(q.intersection(pending)),q_tie=int(p.count(max(p))>1),
                    bt=bt[a] if bt else None,bc=bp[a] if bp else None,b_now=int(i in bf) if bp else None,
                    bh=int(max(bp)>.9) if bp else None,b_op=len(bf.intersection(pending)),b_tie=int(bp.count(max(bp))>1) if bp else None,
                    pair=force or ('direct' if bp else 'none'),context=''.join(map(dec,ids[max(0,start-24):pos+len(str(val))+16])))
def scan(k,raw):
    r=iv[k];assert v.sha(raw)==r['sha'],k
    ev={}
    if r['src']=='H115':
        ev={a['n']:a for a in v.lines(v.checked('traces/'+k[4:]+'.jsonl.gz'))}
    steps=[];ids=[];ed=0;paired=0;high=0;counter=Counter()
    for n,a in enumerate(v.lines(raw),1):
        b,s,q,c,h,t,p,w,bt,bp=v.unpack(a)
        if b+32>len(ids):ids.extend([-1]*(b+32-len(ids)))
        if n in ev:
            e=ev.pop(n);assert [b,h,t,p]==[e[z] for z in ('block','hidden','tokens','probs')]
            bt,bp=e['bf_tokens'],e['bf_probs']
        if not (bp and bt and len(bp)==len(bt)==len(h)):bt=bp=None
        if bp:
            paired+=1;high+=int(max(p)>.90)
            counter['slots']+=len(h)
            counter['q90']+=sum(u>.9 for u in p)
            counter['bf90']+=sum(u>.9 for u in bp)
            counter['early90']+=sum(u>.9>=w0 for u,w0 in zip(p,bp))
            counter['late90']+=sum(w0>.9>=u for u,w0 in zip(p,bp))
        steps.append((n,b,h,t,p,bt,bp,c,ed))
        for i,u in zip(c,w):ids[b+i]=u
        ed+=int(set(c)!=set(q) or any(t[h.index(i)]!=u for i,u in zip(c,w)))
    assert not ev and n==r['steps'] and -1 not in ids,(k,n,r['steps'])
    rs=list(assess(k,r,ids,steps))
    for row in rs:out.write(js.dumps(row)+b'\n')
    return dict(key=k,src=r['src'],uid=r['uid'],mode=r['mode'],sha=r['sha'],steps=n,paired=paired,high=high,
                arithmetic=len(rs),paired_arithmetic=sum(a['pair']!='none' for a in rs),**counter)
def run():
    global out
    logs=[]
    with gzip.open(O/'scan.jsonl.gz','wb',compresslevel=2) as out:
        for k,raw in stream():
            if k in seen:continue
            logs.append(scan(k,raw));seen.add(k)
            if len(seen)%100==0:print(len(seen),k,flush=True)
        for a in jobs:
            k=a['key'];r=iv[k];x=js.loads(probe.read(a['id']+'.json'))
            assert v.sha(js.dumps(a['prompt_ids']))==r['ids_sha']
            b=len(a['prefix_ids']);h,t,p,c,w=x['reference']
            assert x['quant']['tokens']==t and x['quant']['confidence']==p
            step=(a['step'],b,h,t,p,x['bf']['tokens'],x['bf']['confidence'],c,-1)
            rows=list(assess(k,r,a['prefix_ids']+a['ids'],[step],'probe'))
            for row in rows:
                row['probe']=a['id'];out.write(js.dumps(row)+b'\n')
            if not any(z['slot']==a['index'] and z['target']==a['target_digit']+15 for z in rows):print('boundary',a['id'])
    pd.DataFrame(logs).fillna(0).to_csv(O/'coverage.csv',index=False)
    pd.DataFrame([dict(key=k,src=iv[k]['src'],sha=iv[k]['sha']) for k in sorted(set(iv)-seen)],columns=['key','src','sha']).to_csv(O/'missing.csv',index=False)
    print('done',len(seen),Counter(iv[k]['src'] for k in set(iv)-seen))
if __name__=='__main__':run()

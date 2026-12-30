"""Independent checks for policy adherence, coverage, aliasing and conditional queues."""
from pathlib import Path
import orjson as js, pandas as pd, hashlib,gzip,sys
from collections import defaultdict,Counter
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'),keep_default_na=False,low_memory=False)
def lines(n):return map(js.loads,gzip.open(D/(n+'.jsonl.gz')))
def sha(b):return hashlib.sha256(b).hexdigest()
for m in ['inputs','shift_inputs']:
    for k,h in js.loads((D/(m+'.json')).read_bytes()).items():assert sha((D/k).read_bytes())==h
d=read('timing').merge(read('teacher'),on='id',validate='1:1').set_index('id')
obs=pd.read_csv(D/'at_plus1.csv.gz')
assert len(d)==3670 and len(obs)==7340 and obs.key1.nunique()==4404
for i,l,h in lines('blocks'):
    r=d.loc[i]
    typ='unknown' if r.bf_a=='' else 'Pure' if all(int(float(b))==l[0][1][l[0][0].index(x)] for x,b in [(r.A,r.bf_a),(r.B,r.bf_b)]) else 'Mixed'
    assert typ==r.kind
S={r.sid:r for r in read('states').itertuples()}
assert len(S)==4404+304
for r in obs.itertuples():
    w=S[r.key1]
    assert (w.uid,w.mode,w.kind,w.pos,w.token,w.n)==(r.uid,r.mode,r.kind,r.pos,r.at1,r.n)
for r in read('joined_predictions').itertuples():
    w=S['shift_'+str(r.id)]
    assert (w.uid,w.mode,w.kind,w.pos,w.token)==(r.uid,r.mode,r.kind,r.pos,r.at1)
iv={r.key:r for r in read('inventory').itertuples()}
data={};path={};ed={};prefix={};cover={}
for k,n,b,s,ph,*_ in lines('matches'):prefix[k,n]=ph
for file in ['windows','shiftwindows']:
    for k,n,digest,edits,steps,b,last,*extra in lines(file):
        for j,t in steps.items():data[k,int(j)]=t
        if extra:
            for j,ph in extra[0]:prefix[k,j]=ph
        path[k]=digest;ed[k]=edits
        cover[k]=bool(iv[k].complete and iv[k].src!='H31' and (b+32>=24576 or any(t in (151643,151645) for _,t in last)))
assert len(path)==1899
legal=defaultdict(set);forecasts=defaultdict(set);references=set()
for v in read('evidence').itertuples():
    r=S[v.sid];k=v.key;n=r.n;references.add((v.sid,k))
    first=data[k,n];b,st,h,t,p,q,c,w=first
    assert prefix[k,n]==r.prefix_sha and first[:6]==data[r.representative,n][:6]
    assert iv[k].platform==r.platform and iv[k].uid==r.uid and iv[k].mode==r.mode
    x=r.pos;y=int(float(r.competitor))
    assert y==sorted((j for j in h if j!=x),key=lambda j:(-p[h.index(j)],j))[0]
    assert t[h.index(x)]==r.token
    if c==[y] and w==[t[h.index(y)]] and (k,n+1) in data and iv[k].src!='H31':
        _,_,h2,t2,*_=data[k,n+1];forecasts[v.sid].add(t2[h2.index(x)])
    if not cover[k]:continue
    for role in 'ABC':
        steps=[x] if role=='A' else [y,x]
        if any(a[0]>=n+len(steps) for a in ed[k]):continue
        for j,pos in enumerate(steps):
            z=data.get((k,n+j))
            if not z or z[6]!=[pos] or z[7]!=[r.token if j and role=='C' else z[3][z[2].index(pos)]]:break
        else:legal[v.sid,role].add(k)
jobs={r.job:r for r in read('jobs').itertuples()}
roles=read('roles');assert len(roles)==3*(4237+304)
for r in roles.itertuples():
    s=S[r.sid];a=legal[r.sid,r.role]
    assert (r.existing in a if a else r.existing=='')
    assert len({path[k] for k in a})<=1
    assert r.conditional==int(r.role=='C' and not forecasts[r.sid])
    assert (s.B_job==s.C_job)==(forecasts[r.sid]=={s.token})
    assert (r.sid,jobs[r.job].prefix) in references
    if r.existing:assert js.loads(jobs[r.job].program)==ed[r.existing]
    if r.conditional:assert r.depends==s.B_job and jobs[r.depends].status=='run'
    assert s.stage=='include' and s.kind in ['Mixed','Pure']
for scope in ['original','shifted','union_original_first','pilot','strict']:
    a=read('queue_'+scope);b=read('budget').query("scope==@scope and mode=='All' and kind=='All'").iloc[0]
    assert a.job.is_unique
    selected=read('selection');ids=set(selected.sid[selected['in_'+scope]==1])
    assert len(ids)==b.states and set(roles.job[roles.sid.isin(ids)])==set(a.job)
    sizes=Counter(a.status)
    assert (sizes['reuse'],sizes['run'],sizes['run']+sizes['conditional'])==(b.distinct_ready,b.new_min,b.new_max)
    assert set(a.depends)-{''}<=set(a[a.status=='run'].job)
    print(scope,dict(sizes))
p=read('pilot')
assert len(p)==48 and p.uid.nunique()==24 and (p.groupby('uid')['mode'].nunique()==2).all()
assert (p.groupby(['mode','kind']).size()==12).all()
r=dict(verified=True,source_records=len(iv),raw_paths=len(path),anchors=len(S),eligible_roles=len(roles),unique_programs=len(jobs),
       reusable=sum(v.status=='reuse' for v in jobs.values()),run=sum(v.status=='run' for v in jobs.values()),conditional=sum(v.status=='conditional' for v in jobs.values()),python=sys.version.split()[0],pandas=pd.__version__,orjson=js.__version__)
print(r)
(D/'validation.json').write_bytes(js.dumps(r,option=js.OPT_INDENT_2))

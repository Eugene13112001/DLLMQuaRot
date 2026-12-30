"""Verify upstream files and retain complete post-fork blocks for the timing audit."""
from pathlib import Path
import orjson as js,hashlib,zipfile,gzip,sys
import pandas as pd
D=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
refs={}
def src(n,k):
    p=D.parent/f'h{n}_offline'
    man={s[66:]:s[:64] for s in (p/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    f=p/k
    assert sha(f.read_bytes())==man[k]
    refs[str(n)+'/'+k]=man[k]
    return f
def read(n,k):return pd.read_csv(src(n,k),low_memory=False)
def lines(n,k):return map(js.loads,gzip.open(src(n,k)))
x=read(128,'responses.csv.gz')
h=read(133,'events.csv')
v=read(134,'sequence.csv')
blocks={(s['key'],s['n']):s['steps'] for s in lines(123,'input/blocks.jsonl.gz')}
snap={a['row']:a for a in lines(133,'snapshot.jsonl.gz')}
def save(d,k):d.to_csv(D/k,index=False,lineterminator='\n')
save(v[['row','case','delta','review','followups','wait_a','wait_b','commit_a_changed','commit_b_changed','both_signs','current_clean']],'audit134.csv')
def key(u):return u.left,u.ln,u.right,u.rn
lut={key(u):u for u in h.itertuples()}
assert len(lut)==745
recs=[];traces={}
def num(y):return int(y) if pd.notna(y) else None
def add(u,L,R,i,source,exact,primary,ref,row,fid):
    assert L[0][:3]==R[0][:3] and L[0][3]==[u.A] and R[0][3]==[u.B]
    st=sha(js.dumps([u.uid,u.mode,u.bl,u.A,u.B,L[0][:3]]))
    recs.append(dict(id=i,source=source,uid=u.uid,mode=u.mode,kind=u.kind,bl=u.bl,step=u.step,A=u.A,B=u.B,
          left=u.left,right=u.right,ln=u.ln,rn=u.rn,goldA=num(u.goldA),goldB=num(u.goldB),delta=num(u.delta),
          primary=int(primary),exact=int(exact),ref=ref,free=u.free,local=int(u.local),row=row,fid=fid,state=st))
    traces[i]=[L,R]
for u in x.itertuples():
    a=lut.get(key(u))
    L=blocks[u.left,u.ln];R=blocks[u.right,u.rn]
    if a:
        z=snap[a.row]
        assert a.origin=='H130' and z['L']==L and z['R']==R and num(a.delta)==num(u.delta)
        assert (u.kind,u.mode,u.uid,u.local,u.free)==(a.kind,a.mode,a.uid,a.local,a.free)
    add(u,L,R,u.id,u.source,u.exact,u.primary,u.ref,a.row if a else None,u.fid)
for u in h[h.origin=='H131'].itertuples():
    z=snap[u.row];assert u.aligned
    add(u,z['L'],z['R'],4000+u.row,'H131',True,True,'B' if u.bf_first==u.B else 'A' if u.bf_first==u.A else 'other',u.row,u.state)
d=pd.DataFrame(recs)
assert len(d)==3670 and d.row.count()==745 and d.id.is_unique
save(d,'inputs.csv')
save(x[['id','a_delay','b_delay','a_changed','b_changed','a_rev','b_rev','a_ever','b_ever','a_turns','b_turns']],'audit128.csv')
print(d.groupby('source').agg({'id':'size','state':'nunique','fid':'nunique','delta':'count'}))
print(d.groupby('state').source.nunique().value_counts())
print(pd.crosstab(d.source,d.kind))
print('same keys',d.duplicated(['left','ln','right','rn']).sum())
f=Path.home()/'Downloads/h123a.zip'
assert sha(f.read_bytes())==js.loads(src(127,'checks.json').read_bytes())['h123a_sha256']
refs['h123a.zip']=sha(f.read_bytes())
arm=read(128,'controlled.csv').set_index('fid')
rows=[]
with zipfile.ZipFile(f) as z:
    for s in z.read('SHA256.txt').decode().splitlines():assert sha(z.read(s[66:]))==s[:64]
    for j in js.loads(z.read('plan.json'))['plan']:
        r=arm.loc[j['fid']];prefix=set()
        for a in 'ABCE':
            path=[];dg=hashlib.sha256()
            b=z.read(f"results/{j['fid']}_{a}/trace.jsonl.gz")
            for n,line in enumerate(gzip.decompress(b).splitlines(),1):
                u=js.loads(line)
                if type(u)==list:bl,st,q,_,c,h0,t,p=u[:8];w=None
                else:
                    bl,st,q,c,h0,t,p=(u[k] for k in ['block','step','q','chosen','hidden','tokens','probs'])
                    w=u.get('written',u.get('committed_tokens'))
                if w is None:w=[t[h0.index(k)] for k in c]
                if n<=j['n']:dg.update(js.dumps([bl,st,q,h0,t,p,c if n<j['n'] else [],w if n<j['n'] else []]))
                if n<j['n']:continue
                if bl!=j['block']:break
                path.append([h0,t,p,c,w,q])
            prefix.add(dg.hexdigest())
            assert path[0][:5]==traces[r.id][int(a in 'BC')][0][:5]
            rows.append(dict(id=int(r.id),arm=a,steps=path,grade=int(r[a]),prefix=dg.hexdigest(),sha=sha(b)))
        assert len(prefix)==1
assert len(rows)==148
def packed(k,gen):
    (D/k).write_bytes(gzip.compress(b''.join(js.dumps(a)+b'\n' for a in gen),mtime=0))
packed('blocks.jsonl.gz',([i,*t] for i,t in traces.items()))
packed('control.jsonl.gz',rows)
(D/'sources.json').write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))
print('Verified',len(recs),len(rows))

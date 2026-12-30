"""Join the two logged choices. Never run candidate code or a neural model."""
from common import *
from tokenizers import Tokenizer
from functools import lru_cache
import shutil
t=read(132,'pairs.csv');old=read(130,'dataset.csv.gz').query('top2').set_index('state')
new=read(131,'recovered.csv').set_index('state')
tr=read(123,'input/traces.csv').set_index('key')
s=read(123,'input/sources.csv').set_index('key')
nat=read(116,'results/traces.csv').set_index('tag')
blocks={(m['key'],m['n']):m['steps'] for m in map(js.loads,gzip.open(src(123,'input/blocks.jsonl.gz')))}
outs=dict(map(js.loads,gzip.open(src(121,'input/outputs.jsonl.gz'))))
dec=Tokenizer.from_file(str(src(100,'tokenizer.json')))
tok=set()
za=zipfile.ZipFile(Z);zj=zipfile.ZipFile(P/'h115_full.zip');zh=zipfile.ZipFile(P/'h94.zip')
def score(key):
    if key.startswith('115:'):
        a=nat.loc[key[4:]]
        assert a.uid==tr.at[key,'uid'] and a['quant']==tr.at[key,'mode'] and a.length==tr.at[key,'length']
        if a.primary==1 and not a.conditional and not a.grade_conflict and pd.notna(a.native):return int(a.native)
    elif pd.notna(s.at[key,'grade']):return int(s.at[key,'grade'])
@lru_cache(5)
def raw(key):
    u=tr.loc[key]
    if u.src=='H82':a=za.read(U+key+'/trace.jsonl.gz')
    elif u.src=='H115':a=zj.read('source/'+key[4:]+'.jsonl.gz')
    elif u.src=='H94':a=zh.read('results/'+key+'/trace.jsonl.gz')
    else:raise ValueError(key)
    assert sha(a)==u.sha
    rows=[];out={};ed=[];digest=hashlib.sha256()
    for n,line in enumerate(gzip.decompress(a).splitlines(),1):
        bl,st,row=parse(js.loads(line));h,t0,p,c,w,q=row
        rows.append((bl,st,row))
        if set(c)!=set(q) or w!=[t0[h.index(i)] for i in c]:ed.append((n,bl))
        for i,k in zip(c,w):out[bl+i]=k
        digest.update(js.dumps([bl,st,q,c,h,t0,p,w]))
    assert digest.hexdigest()==u.path and n==u.steps and len(ed)==u.edits
    seq=[out[i] for i in range(min(24576,u.length))]
    if key in outs:assert seq==outs[key]
    return rows,seq,ed
def get_branch(key,n,r):
    rows,seq,ed=raw(key)
    assert rows[n-1][:2]==(r.bl,r.step)
    steps=[]
    for bl,st,z in rows[n-1:]:
        if bl!=r.bl:break
        steps.append(z)
    later=[bl-r.bl-32 for j,bl in ed if j>n]
    return steps,seq,later
def save_window(seq,r):
    j=r.bl+32
    return seq[max(0,r.bl-32):j+128]
def write_example(seq,r):
    j=max(0,r.bl-32)
    return dec.decode(seq[j:r.bl+160],skip_special_tokens=False)
def item(x):return None if pd.isna(x) else int(x)
snap=[];contexts=[]
for r in t.itertuples():
    if r.state in old.index:
        h=old.loc[r.state];l,ln,k,kn=h.left,int(h.ln),h.right,int(h.rn)
        L=blocks[l,ln];R=blocks[k,kn];X,Y=outs[l],outs[k]
        for key,seq in ((l,X),(k,Y)):assert sha(js.dumps(seq))==s.at[key,'out']
        a,b=item(h.goldA),item(h.goldB)
        assert a is None or (a==score(l) and b==score(k))
        free=int(h.free);align=bool(h.aligned)
        complete=bool(h.finish)
    else:
        h=new.loc[r.state];assert h.other_side=='A'
        l,ln,k,kn=h.other_key,int(h.other_n),r.key,r.n
        L,X,ed=get_branch(l,ln,r);R,Y,ed2=get_branch(k,kn,r)
        free=min([99999]+ed+ed2);align=True
        complete=bool(tr.at[l,'complete'] and tr.at[k,'complete'])
        a,b=score(l),score(k)
        if not complete or a is None or b is None:a=b=None
    assert (tr.at[l,'uid'],tr.at[l,'mode'])==(r.uid,r.mode)==(tr.at[k,'uid'],tr.at[k,'mode'])
    assert X[:max(0,r.bl)]==Y[:max(0,r.bl)]
    assert L[0][:3]==R[0][:3] and L[0][3:5]==[[r.A],[r.a0]] and R[0][3:5]==[[r.B],[r.b0]]
    assert min(len(L),len(R))>=2
    for steps in [L,R]:
        for u in steps:tok.update(u[1]);tok.update(u[4])
    left=save_window(X,r);right=save_window(Y,r)
    tok.update(left);tok.update(right)
    snap.append(dict(row=r.row,state=r.state,left=l,right=k,ln=ln,rn=kn,L=L,R=R,x=left,y=right,free=free,aligned=align,complete=complete,
                     goldA=a,goldB=b,shaA=tr.at[l,'sha'],shaB=tr.at[k,'sha'],srcA=tr.at[l,'src'],srcB=tr.at[k,'src']))
    contexts.append(dict(row=r.row,uid=r.uid,mode=r.mode,kind=r.kind,contextA=write_example(X,r),contextB=write_example(Y,r)))
    if len(snap)%150==0:print(len(snap),flush=True)
(D/'snapshot.jsonl.gz').write_bytes(gzip.compress(b''.join(js.dumps(z)+b'\n' for z in snap),mtime=0))
save(t,'pairs.csv');save(contexts,'contexts.csv.gz')
(D/'tokens.json').write_bytes(js.dumps({str(k):dec.decode([k],skip_special_tokens=False) for k in sorted(tok)}))
(D/'sources.json').write_bytes(js.dumps(refs))
save(old.reset_index()[['state','a_changed','b_changed','a_rev','b_rev','delta','persist128','same_history','third_n','shock_n','no_followup','single','bound']],'check_old.csv')
print('ready',len(snap),sum(z['goldA'] is not None for z in snap))

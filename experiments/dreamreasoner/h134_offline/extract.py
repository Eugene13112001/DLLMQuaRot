"""Replay logged writes, preserving the two choices and every follow-up. Read-only inputs."""
from pathlib import Path
import orjson as js,hashlib,gzip,zipfile,sys,json
import pandas as pd,numpy as np
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
def sha(b):return hashlib.sha256(b).hexdigest()
refs={}
def src(h,f):
    root=D.parent/f'h{h}_offline'
    man={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    p=root/f
    assert sha(p.read_bytes())==man[f],f
    refs[f'H{h}/'+f]=man[f]
    return p
def read(h,f):return pd.read_csv(src(h,f),low_memory=False)
def save(x,f):pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
d=read(133,'events.csv').query('flip==1').copy()
assert len(d)==133 and d.uid.nunique()==62
tr=read(123,'input/traces.csv').set_index('key')
gr=read(123,'input/sources.csv').set_index('key')
nat=read(116,'results/traces.csv').set_index('tag')
dec=Tokenizer.from_file(str(src(100,'tokenizer.json')))
keys=set(d.left)|set(d.right)
sys.path.insert(0,str(D.parent/'h104_offline'))
from reader import jobs,Z
raw={k:b for _,_,_,k,b,_,_ in jobs('Legacy') if k in keys and sha(b)==tr.at[k,'sha']}
H=zipfile.ZipFile(P/'h94.zip');J=zipfile.ZipFile(P/'h115_full.zip');B=zipfile.ZipFile(Z)
E=zipfile.ZipFile(D.parent/'h106_offline/h82_extra.zip')
def load(k,src):
    if k in raw:return raw[k]
    if src=='H82':
        try:return B.read('dream_h82a_fullbf_order_4layers_24576_v1/results/'+k+'/trace.jsonl.gz')
        except KeyError:return E.read(k+'/trace.jsonl.gz')
    if src=='H35':return (next(P.glob('dream_h35_bf*'))/(k+'.jsonl.gz')).read_bytes()
    if src=='H94':return H.read('results/'+k+'/trace.jsonl.gz')
    if src=='H115':return J.read('source/'+k[4:]+'.jsonl.gz')
    raise ValueError(k)
def parse(u):
    if type(u)==list:bl,s,q,_,c,h,t,p=u[:8];w=None
    else:
        bl,s,q,c,h,t,p=[u[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
        w=u.get('written',u.get('committed_tokens'))
    if w is None:w=[t[h.index(i)] for i in c]
    return [bl,s,q,c,h,t,p,w]
def digest(a):return sha(js.dumps(a))
def decode(x):return dec.decode(x,skip_special_tokens=False)
def first(x,y):return next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
snap={a['row']:a for a in map(js.loads,gzip.open(src(133,'snapshot.jsonl.gz'))) if a['row'] in set(d.row)}
grades={};streams={};manifest=[]
for index,k in enumerate(sorted(keys)):
    r=tr.loc[k];b=load(k,r.src);assert sha(b)==r.sha
    out={};ed=[];steps=[];dg=hashlib.sha256()
    for n,line in enumerate(gzip.decompress(b).splitlines(),1):
        a=parse(js.loads(line));bl,s,q,c,h,t,p,w=a
        dg.update(js.dumps(a))
        if set(q)!=set(c) or w!=[t[h.index(i)] for i in c]:ed.append(n)
        steps.append([bl,s,q,c,w,digest([h,t,p]),digest([h,t]),digest([h])])
        for j,tok in zip(c,w):out[bl+j]=tok
    assert dg.hexdigest()==r.path and n==r.steps and len(ed)==r.edits,k
    seq=[out[i] for i in range(min(24576,r.length))]
    if r.src=='H115':
        v=nat.loc[k[4:]]
        assert v.primary and not v.grade_conflict and not v.conditional and v.uid==r.uid
        a=int(v.native)
    else:
        assert digest(seq)==gr.at[k,'out']
        a=int(gr.at[k,'grade'])
    grades[k]=a
    streams[k]=dict(tokens=seq,text=decode(seq),edits=ed,steps=steps)
    manifest.append(dict(key=k,uid=r.uid,mode=r['mode'],source=r.src,grade=a,n=n,length=len(seq),edits=len(ed),sha=r.sha,output=digest(seq)))
    if index%30==0:print(index,k,flush=True)
save(manifest,'manifest.csv')
def shared(x,y):
    i=0
    while i<min(len(x),len(y)) and x[i]==y[i]:i+=1
    return i
def getsteps(a,n,b):
    return [u for j,u in enumerate(a['steps'],1) if u[0]==b and j>=n]
rows=[];cases={};render=[]
for r in d.itertuples():
    a,b=streams[r.left],streams[r.right]
    assert grades[r.left]==r.goldA and grades[r.right]==r.goldB
    x,y=a['tokens'],b['tokens']
    for side,seq,arm,n in [('x',x,a,r.ln),('y',y,b,r.rn)]:
        assert seq[max(0,r.bl-32):r.bl+160]==snap[r.row][side]
        assert arm['steps'][n-1][:2]==[r.bl,r.step]
    pos=first(x,y)
    assert r.bl<=pos<min(len(x),len(y))
    assert int(pos<r.bl+32)==r.local
    db=r.bl+32*((pos-r.bl)//32)
    more=[(z['steps'][j-1][0],z['steps'][j-1][1]) for z,n in [(a,r.ln),(b,r.rn)] for j in z['edits'] if j>n]
    mb,ms=min(more,default=(999999,0))
    assert min(99999,mb-r.bl-32)==r.free,(r.row,mb,r.free)
    # First different action in the first block with a different committed value.
    u=getsteps(a,r.ln if db==r.bl else 1,db);v=getsteps(b,r.rn if db==r.bl else 1,db)
    i=first([q[3:5] for q in u],[q[3:5] for q in v])
    assert i<min(len(u),len(v))
    s,t=u[i],v[i]
    same_state=s[5]==t[5];same_q=s[2]==t[2]
    action='fork' if db==r.bl else 'later_choice' if same_state and same_q else 'different_logits' if s[6]==t[6] else 'different_tokens'
    later=mb<999999
    label='current_with_more' if db==r.bl and mb==db else 'current_alone' if db==r.bl else 'before_next' if db<mb else 'at_next' if db==mb else 'after_next'
    w,l=(y,x) if r.delta==1 else (x,y)
    pair=(digest(w),digest(l))
    case=cases.setdefault(pair,len(cases)+1)
    if len(render)<case:
        render.append(dict(case=case,uid=r.uid,mode=r.mode,first=pos,common=decode(w[max(0,pos-80):pos]),win=decode(w[pos:pos+160]),loss=decode(l[pos:pos+160]),end_win=decode(w[-200:]),end_loss=decode(l[-200:]),right_hash=pair[0],wrong_hash=pair[1]))
    rows.append(dict(row=r.row,case=case,first=pos,first_block=db,blocks_to_first=(db-r.bl)//32,later=int(later),next_block=mb if later else None,
            placement=label,action=action,exact_action=same_state and same_q,decision_step=s[1],q_a=str(s[2]),q_b=str(t[2]),chosen_a=str(s[3]),chosen_b=str(t[3]),
            next_changes_A=sum(j>r.ln for j in a['edits']),next_changes_B=sum(j>r.rn for j in b['edits']),
            same_after_fork=int(db>r.bl),bf_b=int(r.B==r.bf_first),init_match=int(a['steps'][r.ln-1][5]==b['steps'][r.rn-1][5])))
result=d.merge(pd.DataFrame(rows),on='row',validate='1:1')
save(result,'forks.csv');save(render,'windows.csv.gz')
with gzip.open(D/'branches.jsonl.gz','wb',compresslevel=3) as f:
    for k,z in streams.items():
        z['steps']=[s[:5] for s in z['steps']]
        f.write(js.dumps(dict(key=k,**z))+b'\n')
(D/'sources.json').write_bytes(js.dumps(refs))
print('cases',len(cases),len(keys),result.later.sum(),result.init_match.sum())
print(pd.crosstab(result.placement,result.action));print(pd.crosstab(result.placement,result.delta))

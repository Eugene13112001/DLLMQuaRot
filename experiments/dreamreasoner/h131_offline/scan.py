"""H131 source audit. Launch from repository root with H129 and H123 data."""
import pandas as pd,numpy as np,zipfile,hashlib,gzip,itertools,json,io
import orjson as js
from pathlib import Path
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
def sha(b):return hashlib.sha256(b).hexdigest()
def save(df,name):
    df.to_csv(D/name,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0,'compresslevel':3} if name.endswith('.gz') else None)
hashes={}
def checked(h,name):
    root=Path('out')/f'h{h}_offline'
    man={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    f=root/name
    assert sha(f.read_bytes())==man[name]
    hashes[str(f)]=man[name]
    return f
iv=pd.read_csv(checked(129,'inventory.csv'))
x=pd.read_csv(checked(130,'dataset.csv.gz'),low_memory=False)
tr=pd.read_csv(checked(123,'input/traces.csv')).set_index('key')
h64={a['job']['key']:a['job']['split'] for a in js.loads((H/'index.json').read_bytes())}
assert set(h64)==set(iv[iv.src=='H64'].key)
hashes['H64_index']=sha((H/'index.json').read_bytes())
assert not set(tr[(tr.src!='H64')&(tr.platform=='H200')].uid)&set(iv[iv.src=='H64'].uid)
assert len(iv)==572 and iv.key.is_unique
assert (iv.sha.values==tr.loc[iv.key,'sha'].values).all()
def scan(r,raw):
    assert sha(raw)==r.sha
    pre=hashlib.sha256();path=hashlib.sha256();cap=0;rows=[]
    for bl,gs in itertools.groupby(enumerate(map(js.loads,gzip.decompress(raw).splitlines()),1),key=lambda p:p[1]['block']):
        gs=list(gs);vis={}
        for ix,(n,u) in enumerate(gs):
            h,t,p,q,c,s=[u[k] for k in ('hidden','tokens','probs','q','chosen','step')]
            w=[t[h.index(i)] for i in c]
            if u.get('capture') or u.get('h64_index') is not None:
                cap+=1
                if len(h)>1 and len(c)==len(q)==1:
                    bt,bp=u['bf_tokens'],u['bf_probs']
                    rank=sorted(h,key=lambda k:(-p[h.index(k)],k not in q,k))
                    a,b=rank[:2];ia,ib=h.index(a),h.index(b)
                    assert q==[a] and len(bt)==len(h)==len(bp)
                    slots=u['capture']['positions'] if u.get('capture') else h
                    assert a in slots and b in slots and ix+1<len(gs)
                    bf=sorted(h,key=lambda k:(-bp[h.index(k)],k))
                    teacher='tie' if bp[h.index(bf[0])]==bp[h.index(bf[1])] else 'B' if bf[0]==b else 'A' if bf[0]==a else 'other'
                    kind='Pure' if t[ia]==bt[ia] and t[ib]==bt[ib] else 'Mixed'
                    state=sha(js.dumps([r.uid,r.mode,bl,ix,s,pre.hexdigest(),sorted(vis.items()),[h,t,p,q]]))
                    exact=sha(js.dumps(['H200',r.uid,r.mode,path.hexdigest(),bl,s,h,t,p,q]))
                    c0='A' if c==[a] else 'B' if c==[b] else 'other'
                    rows.append(dict(src=r.src,split=h64.get(r.key,'benchmark'),uid=r.uid,domain=r.domain,mode=r.mode,key=r.key,n=n,
                      block=bl,step=s,ix=ix,A=a,B=b,tokA=t[ia],tokB=t[ib],pA=p[ia],pB=p[ib],masks=len(h),
                      kind=kind,bf=teacher,chosen=c0,gap=p[ia]-p[ib],state=state,exact=exact,tail=r.passes-n,
                      gate=int(bl>=32 and max(p)<=.6 and p[ia]-p[ib]<=.02),prefix=path.hexdigest()))
            for i,v in zip(c,w):vis[i]=v
            path.update(js.dumps([bl,s,q,c,h,t,p,w]))
        pre.update(js.dumps([bl,sorted(vis.items())]))
    assert path.hexdigest()==tr.at[r.key,'path'] and n==r.passes and len(rows)==r.one_side and cap==r.captures,r.key
    return rows
rows=[]
with zipfile.ZipFile(Z) as z:
    for i,r in enumerate(iv.itertuples(),1):
        raw=z.read(U+r.key+'/trace.jsonl.gz') if r.src=='H82' else (H/r.key/'trace.jsonl.gz').read_bytes()
        rows.extend(scan(r,raw))
        if i%100==0:print(i,len(rows),flush=True)
d=pd.DataFrame(rows)
assert len(d)==81803 and d.state.is_unique
old=x[x.top2].copy()
assert set(old.state)<=set(d.state)
d['historical']=d.state.isin(old.state)
print(d.groupby(['src','split','mode','kind','chosen']).size(),flush=True)
u=old.merge(d,on='state',suffixes=['','_new'])
print('labels',pd.crosstab(u.kind,u.kind_new))
assert (u.A==u.A_new).all() and (u.B==u.B_new).all()
# H123 has a stricter prefix hash than H129. Keep only H200 confirmed choices.
byhash=d.set_index('exact')
alts=[]
for g in pd.read_csv(checked(123,'input/gates.csv.gz'),usecols=['key','state','n','chosen'],chunksize=50000):
    g=g[g.state.isin(byhash.index)].copy()
    g['side']=np.where(g.chosen.values==byhash.loc[g.state,'A'].values,'A',np.where(g.chosen.values==byhash.loc[g.state,'B'].values,'B','other'))
    alts.append(g[g.side!='other'])
g=pd.concat(alts,ignore_index=True)
g['source']=tr.loc[g.key,'src'].values
g['complete']=tr.loc[g.key,'complete'].values
assert (tr.loc[g.key,'platform']=='H200').all()
print('gate hits',g.groupby('source').size())
save(g,'matches.csv.gz')
for side in 'AB':
    a=g[(g.side==side)&(g.complete==1)].drop_duplicates('state').set_index('state')
    d['source_'+side]=np.where(d.chosen==side,d.key,d.exact.map(a.key).fillna(''))
    d['line_'+side]=np.where(d.chosen==side,d.n,d.exact.map(a.n).fillna(-1)).astype(int)
d['new']=d.source_A.eq('').astype(int)+d.source_B.eq('').astype(int)
assert not d[d.src=='H64'].historical.any()
save(d,'candidates.csv.gz')
save(iv,'inventory.csv')
save(x[['id','state','uid','mode','kind','bound','top2','exact','aligned','key','n','left','right','ln','rn']],'previous.csv')
(D/'inputs.json').write_text(json.dumps(hashes,indent=2))
print(d.groupby(['src','mode','historical','new']).size())

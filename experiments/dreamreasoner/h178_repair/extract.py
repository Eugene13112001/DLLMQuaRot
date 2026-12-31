"""H178. Audit snapshot and reconstruct temporal order within 32-position blocks."""
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,gzip,hashlib,json,re
from tokenizers import Tokenizer
from functools import lru_cache
root=Path('out')
O=root/'h178_repair'
O.mkdir(exist_ok=True)
manifest={}
def file(k,name):
    f=root/({176:'h176_after',177:'h177_future'}.get(k,f'h{k}_offline'))/name
    with f.open('rb') as h:manifest[str(f)]=hashlib.file_digest(h,'sha256').hexdigest()
    return f
def read(k,n):return pd.read_csv(file(k,n),dtype={'key':str},low_memory=False)
def lines(k,n):return dict(map(js.loads,gzip.open(file(k,n+'.jsonl.gz'))))
def save(x,n):
    pd.DataFrame(x).to_csv(O/n,index=False,compression={'method':'gzip','mtime':0,'compresslevel':2} if n.endswith('gz') else None)
d=read(176,'pairs.csv.gz')
s=read(166,'all.csv.gz')
t=d.merge(s[['key','Adig','Bdig','different','available','include','pair']],on='key',validate='1:1')
assert len(t)==3744
assert (t.Adig==t.Adigest).all() and (t.Bdig==t.Bdigest).all()
texts=lines(161,'texts')
seq=lines(160,'sequences')
tok=Tokenizer.from_file(str(file(150,'tokenizer.json')))
with np.load(file(176,'blocks.npz')) as z:arr={k:z[k] for k in z.files}
events=read(176,'events.csv.gz')
by={k:g.sort_values('n') for k,g in events.groupby('key')}
empty=events.iloc[:0]
keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
rem=[i for i in range(256) if i not in keep]
dec=dict(zip(map(chr,keep+list(range(256,256+len(rem)))),keep+rem))
@lru_cache(None)
def raw(i):return bytes(dec[c] for c in tok.id_to_token(i))
def view(h,l,r):return tok.decode(seq[h][max(0,l):r],skip_special_tokens=False)
meta=read(165,'texts.csv').set_index('digest')
lookup={getattr(r,q+'dig'):getattr(r,q+'_sha') for r in t.itertuples() for q in 'AB'}
assert len(lookup)==1410
@lru_cache(None)
def ends(g):
    x=seq[lookup[g]]
    assert hashlib.sha256(js.dumps(x)).hexdigest()==g
    bb=[raw(i) for i in x]
    assert b''.join(bb).decode(errors='replace')==texts[g]
    return np.cumsum([len(b) for b in bb])
def token(g,i):return int(ends(g).searchsorted(len(texts[g][:i].encode()),side='right'))
@lru_cache(None)
def times(k):
    z=arr[k]
    return z[:,33:].reshape(-1)[-z[0,0]:] if z[0,0]<=0 else np.r_[np.zeros(z[0,0]),z[:,33:].reshape(-1)]
def block(k,b):
    x=arr[k];i,r=divmod(b-x[0,0],32)
    assert r==0 and 0<=i<len(x)
    return x[i,1:33],x[i,33:]
def reveal(r):
    a,b=r.Akey,r.Bkey
    ai,at=block(a,r.bl);bi,bt=block(b,r.bl)
    ma=at-r.An;mb=bt-r.Bn
    valid=(np.arange(32)+r.bl>=0)&(at>0)&(bt>0)
    mask_equal=np.array_equal(valid&(ma<0),valid&(mb<0))
    val_equal=not np.any(valid&(ma<0)&(mb<0)&(ai!=bi))
    pre=seq[r.A_sha][:max(0,r.bl)]==seq[r.B_sha][:max(0,r.bl)]
    first=np.flatnonzero(valid&(ai!=bi))
    rejoin=-1
    if mask_equal and val_equal:
        states={}
        for i in range(max(ma)+1):
            states[tuple(np.where(valid&(ma<=i),ai,-1))]=i
        for j in range(max(mb)+1):
            u=tuple(np.where(valid&(mb<=j),bi,-1))
            if u in states:
                rejoin=max(states[u],j);break
    end=r.bl+32
    return dict(key=r.key,identical_input=int(mask_equal and val_equal and pre),
        rejoin_steps=rejoin,in_block_change=len(first),same_block=int(not len(first)),
        reset=int(rejoin>=0 and pre),later_change=int(r.different>=end),
        prefix_same=int(pre),target_changed=int((ai[r.A]!=bi[r.A]) or (ai[r.B]!=bi[r.B])),
        first_delta=r.different-r.bl if r.different>=0 else None)
if __name__=='__main__':
    q=pd.DataFrame([reveal(r) for r in t.itertuples()])
    t=t.merge(q,on='key',validate='1:1')
    save(t,'all_pairs.csv.gz')
    print(t.groupby('design')[['identical_input','same_block','reset','later_change']].sum())
    # Only errors already materialized in both masked inputs can qualify.
    sh=read(166,'shared.csv').merge(t[['key','An','Bn','Akey','Bkey','identical_input','reset','same_block','rejoin_steps','target_changed','in_block_change','Asource','Bsource','A','B','primary']].rename(columns={'primary':'H176_main'}),on='key')
    for s in 'AB':
        sh[s+'done']=[int(max(times(k)[:e+1])) for k,e in zip(sh[s+'key'],sh.end)]
        known=sh[s+'_prefix_done'].notna()
        assert (sh.loc[known,s+'done']==sh.loc[known,s+'_prefix_done']).all()
    sh['prior']=(sh.Adone<sh.An)&(sh.Bdone<sh.Bn)
    sh['repair_delta']=sh.B_repair-sh.A_repair
    sh['review_delta']=sh.B_revision-sh.A_revision
    sh['same_repair']=sh.repair_delta.eq(0)
    sh['admissible']=sh.prior&sh.identical_input.eq(1)&sh.family.eq('order')
    save(sh,'manual.csv')
    print(sh.groupby(['timing','admissible','mode']).agg({'key':'size','uid':'nunique','pair':'nunique','repair_delta':lambda x:x.abs().sum()}))
    # Extra screen, same wrong integer statement or proposed answer in both drafts.
    eq=read(161,'equations.csv.gz')
    eq=eq[eq.digest.isin(lookup)&eq.phase.eq('draft')&eq.wrong.eq(1)].copy()
    eq['pos']=[token(g,i) for g,i in zip(eq.digest,eq['at'])]
    eq['begin']=[token(g,i) for g,i in zip(eq.digest,eq.start)]
    eq['label']=eq.expr+'='+eq.stated.astype(str)
    eq['type']='equation'
    prop=read(165,'proposals.csv')
    prop=prop[prop.hit.eq(0)].copy()
    prop['pos']=[token(g,i+len(p)-1) for g,i,p in zip(prop.digest,prop.char,prop.phrase)]
    prop['begin']=prop.token
    prop['label']=prop.num.astype(str);prop['type']='answer'
    claims=pd.concat([eq,prop],ignore_index=True)
    save(claims,'claim_candidates.csv')
    links=[]
    for z in 'AB':
        f=t.merge(claims[['digest','label','type','pos','begin']],left_on=z+'dig',right_on='digest')
        f['done']=[int(max(times(k)[:p+1])) for k,p in zip(f[z+'key'],f.pos)]
        f=f[f.done<f[z+'n']]
        links.append(f[['key','label','type','pos','begin','done']].sort_values('pos').drop_duplicates(['key','type','label']))
    extra=links[0].merge(links[1],on=['key','label','type'],suffixes=('_A','_B')).merge(t,on='key')
    save(extra,'both_claims.csv')
    print(extra.groupby(['type','uid']).agg({'key':'size','pair':'nunique'}).head(30))
    # Find candidate aliases with the same error phrase but without requiring identical earlier wording.
    anch=read(161,'anchors.csv').merge(read(161,'index.csv')[['num','digest']],on='num')
    notes=[]
    for r in anch.query("phase=='draft' and status=='specific'").itertuples():
        text=texts[r.digest];stop=r.stop if r.num!=118 else text.index(' ). Wait',r.char)+2
        phrase=text[r.char:stop]
        hits={}
        for g in meta.index[meta.uid.eq(r.uid)]:
            j=texts[g].find(phrase)
            if j<0:continue
            i=token(g,j+len(phrase)-1)
            if i>=meta.at[g,'draft']:continue
            hits[g]=(i,' '.join(texts[g][max(0,j-65):j+len(phrase)+65].split()))
        for v in t[t.uid==r.uid].itertuples():
            if v.Adig not in hits or v.Bdig not in hits:continue
            ia,xa=hits[v.Adig];ib,xb=hits[v.Bdig]
            if max(times(v.Akey)[:ia+1])>=v.An or max(times(v.Bkey)[:ib+1])>=v.Bn:continue
            notes.append(dict(key=v.key,seed=r.num,uid=v.uid,phrase=phrase,A=xa,B=xb,matched=v.key in set(sh.key),pair=v.pair))
    save(notes,'alias_review.csv')
    print('additional',pd.DataFrame(notes).query('not matched').groupby(['uid','seed']).size().head(25))
    (O/'inputs.json').write_text(json.dumps(manifest,indent=2))

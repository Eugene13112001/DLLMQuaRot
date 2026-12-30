"""Rebuild frozen pre-choice tables. Input manifests H123, H123-A and H115."""
import gzip, hashlib, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
import orjson as js

O=Path(__file__).resolve().parent
R=next(p for p in O.parents if (p/'out/h123_offline').is_dir())
S=R/'out/h123_offline'
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'
hashes={}
def check(f,h=None):
    v=hashlib.sha256(f.read_bytes()).hexdigest()
    assert h is None or h==v, f
    hashes[f.name]=v
    return f

m={s[66:]:s[:64] for s in (S/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
def read(k):
    return pd.read_csv(check(S/k,m[k]),low_memory=False)
d=read('input/branches.csv.gz')
audit=read('results/path_audit.csv.gz')
d=d.merge(audit[['id','fid','source','exact']],on=['id','fid','source'],how='left',validate='1:1')
assert len(d)==3586 and d.id.is_unique and d.grade.equals(d.delta.notna())
assert (d.goldB-d.goldA).equals(d.delta)
assert d[d.source=='historical'].groupby('fid').primary.sum().eq(1).all()
assert d.loc[d.kind=='Pure',['agree_A','agree_B']].eq(1).all().all()
assert d.loc[d.kind=='Mixed',['agree_A','agree_B']].eq(0).any(axis=1).all()
F=d.loc[:,'depth':'hist4'].columns.tolist()
H=[c for c in d if c.startswith('H_')]
assert len(F)==26 and len(H)==28
keys='id source fid uid mode kind strict ref bench bl A B goldA goldB delta primary exact same_history clean no_followup single local_leader_A actual_swap hh policy_left policy_right'.split()
d=d[keys+F+H].copy()
d['C']=d['E']=np.nan

# Same within-block pre-choice features as H121, including the current estimates.
def at(data,n,a,b):
    past=[]
    for i,line in enumerate(gzip.decompress(data).splitlines(),1):
        v=js.loads(line)
        if isinstance(v,list):
            bl,step,q,_,c,h,t,p=v[:8]
        else:
            bl,step,q,c,h,t,p=[v[k] for k in ('block','step','q','chosen','hidden','tokens','probs')]
        if step==1: past=[]
        if i==n: break
        past.append((h,t,p))
    assert i==n and q==[a] and p[h.index(a)]==max(p) and a!=b
    u=dict(bl=bl,step=step,h=h,t=t,p=p,past=past)
    return bl,pre(u,a,b),t[h.index(a)],t[h.index(b)]
def pre(u,a,b):
 h,t,p=u['h'],u['t'],u['p'];i,j=h.index(a),h.index(b)
 x=dict(depth=np.log1p(max(0,u['bl'])),masks=len(h),step=u['step'],sep=abs(a-b),signed=a-b,mean=np.mean(p),gap=p[i]-p[j],top=p[i],std=np.std(p),rankB=sum(v>p[j] for v in p),same_token=int(t[i]==t[j]))
 hist=[]
 for l,z in enumerate([a,b]+[v for v in h if v not in (a,b)]):
  past=[(y[hh.index(z)],w[hh.index(z)]) for hh,y,w in u['past'] if z in hh]+[(t[h.index(z)],p[h.index(z)])]
  y,w=zip(*past);prev=w[-2] if len(w)>1 else w[-1]
  feat=[float(len(y)>1 and y[-2]!=y[-1]),sum(v!=q for v,q in zip(y,y[1:]))/max(len(y)-1,1),len(set(y))-1,w[-1]-prev,max(w)-min(w)]
  if l<2:x.update({name+str(l):k for name,k in zip(['last','changes','unique','dp','span'],feat)})
  else:hist.append(feat)
 for n,v in enumerate(np.mean(hist,axis=0) if hist else np.zeros(5)):x['hist'+str(n)]=v
 return x
# Combine independently checked H123-A outcomes with their reconstructed state.

old=d[d.source.eq('H94')].set_index('fid')
arms=pd.read_csv(check(R/'experiments/dreamreasoner/h123a_ext1/results/confidence_forks.csv')).set_index('fid')
assert set(old.index)==set(arms.index)
rep=[]
with zipfile.ZipFile(check(P/'h123a.zip','80e8083acc7a88203663ed2e5e5b8120fbeb64fa893657f1642c547797d5b0e7')) as z:
    for j in js.loads(z.read('plan.json'))['plan']:
        f=j['fid']
        r=old.loc[f].copy()
        a=arms.loc[f]
        assert (r.uid,r['mode'],r.kind,r.ref,r.goldA,r.goldB)==(a.uid,a['mode'],a.kind,a.ref,a.A,a.B)
        bl,x,_,_=at(z.read(f'results/{f}_A/trace.jsonl.gz'),j['n'],r.A,r.B)
        assert bl==r.bl and x['top']==a.confidence and np.allclose(r[F[:11]].astype(float),[x[k] for k in F[:11]])
        r['past_recomputed']=int(not np.allclose(r[F].astype(float),[x[k] for k in F]))
        for k in F: r[k]=x[k]
        r[H]=np.nan
        r.update(dict(source='H123A',hh=0,exact=True,single=1,no_followup=True,same_history=1,C=a.C,E=a.E,
                      policy_left='A',policy_right='B',id=10000+len(rep)))
        r['fid']=f
        rep.append(r)
print('Verified repaired',len(rep),'past changed',sum(v.past_recomputed for v in rep))
d=pd.concat([d,pd.DataFrame(rep)],ignore_index=True)
assert len(rep)==37 and d.id.is_unique
assert np.isfinite(d[F]).all().all() and np.isfinite(d.loc[d.hh.eq(1),H]).all().all()
for k in ['hh','primary','single','no_followup','local_leader_A','actual_swap','same_history','clean']:
    d[k]=d[k].eq(1)
assert d.hh.equals(d.H_cos8.notna())
d.to_csv(O/'pairs.csv.gz',index=False)
plan=js.loads(check(R/'out/h123b_ext1/plan.json').read_bytes())
matched=read('results/matched24.csv').set_index('state')
tr=read('input/traces.csv').set_index('key')
assert len(plan)==len(matched)==192 and set(matched.index)=={j['state'] for j in plan}
assert not set(d.uid)&set(matched.uid)
rows=[]
with zipfile.ZipFile(P/'h115_full.zip') as z:
    for tag,group in pd.DataFrame(plan).groupby('tag'):
        b=z.read(f'source/{tag}.jsonl.gz')
        assert hashlib.sha256(b).hexdigest()==tr.at['115:'+tag,'sha']
        for j in group.itertuples():
            row=matched.loc[j.state]
            assert (row.uid,row['mode'],row.A,row.B,row.kind,row.n)==(j.uid,j.quant,j.A,j.B,j.kind,j.n)
            bl,x,ta,tb=at(b,j.n,j.A,j.B)
            assert (bl,ta,tb,x['top'],x['masks'],x['step'])==(j.block,j.ta,j.tb,row.conf,row.masks,j.step)
            rows.append(dict(fid=j.fid,state=j.state,uid=j.uid,mode=j.quant,kind=j.kind,A=j.A,B=j.B,**x))
assert len(rows)==192
pd.DataFrame(rows).to_csv(O/'blind.csv',index=False)
(O/'inputs.json').write_bytes(js.dumps(hashes,option=js.OPT_INDENT_2))
print('Blind H123-B states',len(rows),'tasks',matched.uid.nunique())

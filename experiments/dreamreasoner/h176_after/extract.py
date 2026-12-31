"""Reconstruct the archived gate-level teacher comparisons and the fork ledger."""
import gzip, hashlib, json
from pathlib import Path
import orjson as js
import numpy as np
import pandas as pd

O=Path('out/h176_after')
O.mkdir(exist_ok=True)
manifest={}
def file(k,name):
    f=Path(f'out/h{k}_offline')/name
    with f.open('rb') as h:
        manifest[str(f)]=hashlib.file_digest(h,'sha256').hexdigest()
    return f
def read(k,name,**kw):
    return pd.read_csv(file(k,name),low_memory=False,**kw)
def lines(k,name):
    with gzip.open(file(k,name),'rb') as f:
        for line in f: yield js.loads(line)
def save(t,name):
    t.to_csv(O/(name+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':2,'mtime':0})

def pairs():
    p=read(160,'pairs_input.csv.gz')
    a=read(160,'branches.csv.gz')
    z=read(160,'controlled.csv')
    a['design']='order'
    z['design']='value'
    t=pd.concat([a,z],ignore_index=True).merge(p[['id','state','ref','source','A','B','native','fid']],on='id',validate='m:1')
    assert len(t)==3744 and t.key.is_unique
    c=read(160,'catalog.csv').set_index('sha')
    for s in 'AB':
        for name in ['key','archive','source','digest','uid','mode']:
            t[s+name]=t[s+'_sha'].map(c[name])
        for name in ['uid','mode']: assert (t[s+name]==t[name]).all()
    assert (t.delta.fillna(99)==(t.gradeB-t.gradeA).fillna(99)).all()
    t['base']=t.design.eq('order') & t.conflict & t.pick & t.same_prefix.eq(1) & t.preloop.eq(0)
    t['primary']=False
    i=t[t.base].sort_values(['bl','step','id']).drop_duplicates(['A_sha','B_sha']).index
    t.loc[i,'primary']=True
    assert t.loc[t.base,'ref'].eq('B').all() and t.loc[t.base,'native'].all()
    t['bench']=t.uid.str.split('/').str[0]
    return t,c.loc[sorted(set(t.A_sha)|set(t.B_sha))].reset_index()

def events(c):
    # H115/H141 supply a BF16 replay for every eligible native step.
    train=read(150,'traces.csv').set_index('tag')
    idx=c[c.archive=='native'].set_index('key')
    assert (idx.sha==train.loc[idx.index,'sha256']).all()
    a=read(141,'native.csv.gz',usecols='key n block step label A a0 abf b_pos b_tok b_teacher'.split())
    a=a[a.key.isin(idx.index)]
    assert (a.key.value_counts().reindex(idx.index,fill_value=0)==train.loc[idx.index,'gates']).all()
    rows=[]
    for r in a.itertuples():
        p=int(r.label>=2)
        u=int(r.a0!=r.abf)
        v=int(r.b_tok!=r.b_teacher) if p else u
        assert r.label==2*p+(u|v)
        rows.append((r.key,r.n,r.block,r.step,1,1,0,0,p,v,u,p,p*v,p*(1-(u|v)),p*(u|v)))
    # H111 hashes include platform, task, quantizer, full earlier decoding path,
    # current mask, native probabilities, tokens and proposed positions.
    idx=c[c.archive=='edits'].set_index('key')
    cov=read(111,'coverage.csv').loc[lambda d:d.key.isin(idx.index)].set_index('key')
    assert (idx.sha==cov.loc[idx.index,'trace_sha']).all()
    don={};bad=set();raw={}
    for f in ('events','extra'):
        for k,ev in lines(111,f+'.jsonl.gz'):
            if k in idx.index:raw[k]=ev
            for n,b,s,st,gate,q,act,bf in ev:
                if gate and bf and don.setdefault(st,bf)!=bf:bad.add(st)
    for st in bad:don.pop(st)
    assert set(raw)==set(idx.index)
    for k,ev in raw.items():
        assert sum(int(x[4]) for x in ev)==cov.at[k,'gates']
        for n,b,s,st,gate,q,act,bf in ev:
            edit=int(q!=act)
            ref=(bf or don.get(st)) if gate else None
            if ref:
                (x,old),=q
                j,gap,qf,bt,ba=ref
                p,v,u=int(x!=j),int(qf!=bt),int(old!=ba)
                assert p or u==v
                actual=int([z[0] for z in act]!=[j])
                vals=(p,v,u,actual,p*v,p*(1-(u|v)),p*(u|v))
            else: vals=(None,)*7
            rows.append((k,n,b,s,int(gate),int(bool(ref)),int(bool(ref) and not bf),edit,*vals))
    t=pd.DataFrame(rows,columns='key n block step gate known borrowed edit P T U actual joint pure mixed'.split())
    assert not t.duplicated(['key','n']).any()
    assert (t.known<=t.gate).all()
    print('Conflicting donor states',len(bad),'events',len(t))
    print(t.groupby(t.key.map(c.set_index('key').source))[['gate','known','borrowed','edit']].sum())
    save(t,'events')
    return t

def blocks(c,t):
    # Store only relevant traces, verify position values and exact times independently.
    wanted=c.set_index('key')
    inv=read(155,'inventory.csv').set_index('key')
    assert (inv.loc[wanted.index,'sha']==wanted.sha).all()
    arr={}
    for f in ('native','edits'):
        for k,u,m,src,bs,checks in lines(155,f+'.jsonl.gz'):
            if k not in wanted.index:continue
            assert u==wanted.at[k,'uid'] and m==wanted.at[k,'mode']
            b=np.array([z[0] for z in bs])
            assert (np.diff(b)==32).all()
            ids=np.array([z[1] for z in bs],dtype='i4')
            tm=np.array([z[2] for z in bs],dtype='i4')
            arr[k]=(int(b[0]),ids,tm)
    assert set(arr)==set(wanted.index)
    for s in 'AB':
        steps=[];ns=[]
        for r in t.itertuples():
            first,ids,tm=arr[getattr(r,s+'key')]
            ix,rem=divmod(r.bl-first,32)
            assert rem==0 and 0<=ix<len(tm)
            pos=getattr(r,s) if r.design=='order' else getattr(r,'B' if r.armB=='B' else 'A')
            n=tm[ix,pos]
            steps.append(int(n-(tm[ix-1].max() if ix else 0)))
            ns.append(n)
        t[s+'n']=ns
        t[s+'step_check']=steps
        print(s,'step offsets', (t[s+'step_check']-t.step).value_counts().head(6))
    np.savez(O/'blocks.npz',**{k:np.column_stack([np.arange(b,b+32*len(ids),32),ids,tm]).astype('i4') for k,(b,ids,tm) in arr.items()})

if __name__=='__main__':
    t,c=pairs()
    print('Pairs',len(t),t.primary.sum(),len(c))
    events(c)
    blocks(c,t)
    save(t,'pairs');save(c,'traces')
    (O/'inputs.json').write_text(json.dumps(manifest,indent=2))

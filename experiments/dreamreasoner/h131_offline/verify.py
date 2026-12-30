"""Independent offline checks of the exported selection and counts, runnable inside ZIP after extraction."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,gzip,orjson as js,json
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
def sha(v):return hashlib.sha256(v).hexdigest()
x=read('candidates.csv.gz')
p=read('plan.csv');e=read('recovered.csv');h=read('previous.csv')
a=read('diagnostic.csv')
assert len(x)==81803 and x.exact.is_unique and x.state.is_unique
assert len(h)==572 and h.top2.sum()==476 and len(e)==269
assert not set(e.state)&set(h.state)
assert e.complete_alt.sum()==228 and (e.bound!=0).sum()==190
assert ((e.lossB_low-e.lossA_high>1e-10).astype(int)-(e.lossB_high-e.lossA_low< -1e-10).astype(int)==e.bound).all()
assert len(a)==1000 and a.job.is_unique and not set(a.state)&(set(e.state)|set(h.state))
assert a.kind.eq('Mixed').all() and (a.bf=='B').all() and a['new'].eq(1).all()
assert a.paired_128.sum()==194 and a.minimum_128.sum()==187
assert a[a.paired_128].uid.nunique()==97 and a.groupby('pair_no').uid.nunique().max()==1
assert set(p.uid).isdisjoint(set(a.uid)|set(e.uid)|set(h.uid))
assert (p.branch=='B').all() and p.job.is_unique and p.state.is_unique and not p.duplicated(['key','block']).any()
assert len(p)==1052 and len(p.uid.unique())==22 and (p.groupby('quartet').size()==4).all()
assert p.groupby('quartet').uid.nunique().max()==p.groupby('quartet').bfB.nunique().max()==1
assert not p.duplicated(['quartet','mode','kind']).any()
assert len(read('bf_winner_only.csv'))==380
assert set(p[p.quartet<=64].state)==set(read('pilot.csv').state)
assert (x.set_index('state').loc[p.state,'gate']==1).all()
s=D/'training_inputs'
index={i['job']['key']:i for i in js.loads((s/'index.json').read_bytes())}
assert set(index)==set(p.key) and all(j['job']['split']=='train' for j in index.values())
assert len(js.loads((s/'prompts.json').read_bytes()))==22
for k,g in p.groupby('key'):
    raw=(s/(k+'.jsonl.gz')).read_bytes()
    assert sha(raw)==index[k]['sha']['trace.jsonl.gz']==g.trace_sha.iloc[0]
    byline={v.n:v for v in g.itertuples()};found=0;prefix=hashlib.sha256()
    for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
        u=js.loads(line)
        b,step,q,c,m,t,pr=[u[v] for v in ('block','step','q','chosen','hidden','tokens','probs')]
        if n in byline:
            r=byline[n];found+=1
            assert prefix.hexdigest()==r.prefix
            assert sha(js.dumps(['H200',r.uid,r.mode,r.prefix,b,step,m,t,pr,q]))==r.exact
            assert (b,step,c,q)==(r.block,r.step,[r.A],[r.A])
            order=sorted(m,key=lambda j:(-pr[m.index(j)],j not in q,j))
            assert [r.A,r.B]==order[:2] and r.B==r.open_pos and t[m.index(r.B)]==r.write_token==r.tokB
            assert r.tokA==t[m.index(r.A)] and b>=32 and max(pr)<=.60 and max(pr)-sorted(pr)[-2]<=.02
            assert r.observe_pos==r.A and r.abs_A==b+r.A and r.abs_B==b+r.B
            assert (r.kind=='Pure')==all(t[m.index(i)]==u['bf_tokens'][m.index(i)] for i in order[:2])
            bp=u['bf_probs'];assert r.bfB==(bp[m.index(r.B)]>max(bp[j] for j in range(len(m)) if m[j]!=r.B))
        prefix.update(js.dumps([b,step,q,c,m,t,pr,[t[m.index(i)] for i in c]]))
    assert found==len(g)
for f,rows in [('plan',p),('recovered',e)]:
    z=read(f+'_states.csv')
    v=np.load(D/(f+'_bf16.npy'),allow_pickle=False,mmap_mode='r')
    assert v.shape==(len(z),2,4,4096) and v.dtype==np.uint16
    assert (z.state==rows.state).all()
    for g in z.itertuples():assert sha(v[g.row].tobytes())==g.sha
combined=pd.concat([h[h.top2],e])
for y in read('baseline.csv').itertuples():
    b=combined[(combined['mode']==y.mode)&(combined.kind==y.kind)]
    assert len(b)==y.raw and (b.bound!=0).sum()==y.known
for r in read('budget.csv').itertuples():
    b=p[p.quartet<=r.per_cell]
    assert len(b)==r.new_B_once==r.full_if_graded==r.reuse_A and (b.n-1).sum()==r.prefix_steps_naive
    assert b.groupby(['mode','kind']).size().eq(r.per_cell).all()
out=dict(snapshot=len(x),h130=len(h),top2=len(combined),extra=len(e),signed=int(combined.bound.ne(0).sum()),pilot=256,plan=len(p),tasks=22,verified_inputs=len(index),repeated_blocks=0,heldout_train_overlap=0)
print(out)
(D/'validation.json').write_text(json.dumps(out,indent=2))

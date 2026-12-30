"""Independent reconstruction from packed inputs, including a no-change negative control."""
from pathlib import Path
import pandas as pd,numpy as np,gzip,json,hashlib,itertools
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n)
def stream(n):return map(json.loads,gzip.open(D/n))
refs=json.loads((D/'sources.json').read_bytes())
for n in ['timing.csv','blocks.jsonl.gz','controlled.csv','control.jsonl.gz']:
    assert hashlib.sha256((D/n).read_bytes()).hexdigest()==refs['135/'+n]
m=read('timing.csv').set_index('id');s=read('delays.csv.gz').set_index(['id','side'])
z=read('pairs.csv');w=read('third_positions.csv.gz').set_index(['id','position'])
total=0
for i,l,r in stream('blocks.jsonl.gz'):
    assert l[0][:3]==r[0][:3]
    for side,branch,pos in [('a',r,l[0][3][0]),('b',l,r[0][3][0])]:
        v=s.loc[i,side]
        history=[]
        for h,t,p,c,y,q in branch:
            history.append(dict(zip(h,t))[pos])
            if pos in c:break
        assert history[0]==v.old and y[c.index(pos)]==v.new==history[-1]
        assert v.wait==len(history)-1 and v['first']==next((j for j,x in enumerate(history) if x!=history[0]),0)
    for pos in set(l[1][0]).intersection(r[1][0]):
        g=w.loc[i,pos];total+=1
        assert g.old==l[0][1][l[0][0].index(pos)]
        for branch,side in [(l,'a'),(r,'b')]:
            assert g[side+'_new']==dict(zip(*branch[1][:2]))[pos]
            assert g[side+'_w']==next(y[c.index(pos)] for _,_,_,c,y,_ in branch if pos in c)
assert total==len(w)
a=read('arms.csv').set_index(['id','arm'])
c=read('controls_annotated.csv')
u={(i,k):x for i,k,x in stream('suffix.jsonl.gz')}
tr={(x['id'],x['arm']):x for x in stream('control.jsonl.gz')}
for v in c.itertuples():
    k=v.natural;f=v.forced;i=v.id
    assert a.at[(i,k),'score']-a.at[(i,f),'score']==v.effect
    first=next((j for j,(x,y) in enumerate(itertools.zip_longest(tr[i,k]['steps'],tr[i,f]['steps'])) if x!=y),None)
    if not v.changed:assert first is None and not v.effect and u[i,k]==u[i,f]
    else:
        assert first==v.wait
        x,y=[tr[i,h]['steps'][first] for h in [k,f]]
        assert x[:4]==y[:4] and x[5]==y[5]
        assert [p for p,t,q in zip(x[3],x[4],y[4]) if t!=q]==[v.pos]
        assert u[i,k][v.pos]==v.new and u[i,f][v.pos]==v.old
    assert sum(x!=y for x,y in itertools.zip_longest(u[i,k][:32],u[i,f][:32]))==v.n_diff+v.changed
assert (len(m),len(s),len(z),len(c),len(a),len(tr),len(u))==(3670,7340,3670,74,148,148,148)
assert m.loc[m.main==1].state.nunique()==m.main.sum()==1444
assert c.uid.nunique()==26 and c.changed.sum()==58 and ((c.effect==1).sum(),(c.effect==-1).sum())==(12,19)
w=w.reset_index()
g=w[(w.main==1)&(w.kind=='Pure')&(w.a_neighbor!=w.b_neighbor)&(w.a_same==w.a_neighbor)&(w.b_same==w.b_neighbor)]
assert len(g)==167
v=np.where(g.a_same,g.a_new,g.b_new)!=g.old
x=np.where(g.a_same,g.b_new,g.a_new)!=g.old
assert v.sum()==129 and x.sum()==91
b=read('same_fork.csv').groupby('uid')['diff'].sum().to_numpy()
assert (np.abs(np.array(list(itertools.product([-1,1],repeat=len(b))))@b)>=abs(sum(b))).mean()==.0625
t=read('contrasts.csv');q=np.load(D/'bootstrap.npz')
for j,v in t.dropna(subset=['p']).iterrows():
    s0=q['row_'+str(j)];assert np.allclose([v.lo,v.hi],np.quantile(s0,[.025,.975]))
    assert np.isclose(v.p,(1+(abs(s0-v.delta)>=abs(v.delta)-1.e-10).sum())/(1+len(s0)))
html=(D/'H137_Cases.html').read_text(encoding='utf-8')
assert html.count('<article ')==74 and all('id="i'+str(v.id)+v.side+'"' in html for v in c.itertuples())
res=dict(verified=True,comparisons=len(m),additional=len(read('extra_contrasts.csv')),primary=int(m.main.sum()),delays=len(s),third_positions=total,controls=len(c),forced=58,identical_noops=16,cards=74,paired_forks=len(read('same_fork.csv')),bootstrap_checks=len(q.files))
print(res);(D/'validation.json').write_text(json.dumps(res,indent=2))

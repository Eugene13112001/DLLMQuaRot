"""Reconstruct forecast timing and controlled outcomes independently from saved steps."""
import orjson as js,json,gzip,itertools
import pandas as pd,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'))
def load(n):return map(js.loads,gzip.open(D/n))
g=read('timing').set_index('id');ctrl=read('controlled').set_index('id')
x=g[g.main==1]
assert len(g)==3670 and g.delta.count()==2640 and g.uid.nunique()==311
assert len(x)==1444 and x.uid.nunique()==211 and x.state.is_unique
assert (x.goldB-x.goldA==x.delta).all() and g[g.wide==1].state.nunique()==1477
assert len(set(g.left)|set(g.right))==1464 and len(ctrl)==37
def check(r,s,path,pos):
    vals=[dict(zip(step[0],step[1]))[pos] for step in path if pos in step[0]]
    written=[dict(zip(step[3],step[4]))[pos] for step in path if pos in step[3]]
    assert len(written)==1 and len(vals)==r[s+'_wait']+1
    assert vals[-1]==r[s+'_forecast'] and written[0]==r[s+'_written']
    assert vals[0]==r[s+'_initial'] and (written[0]!=vals[0])==r[s+'_changed']
    assert next((i for i,y in enumerate(vals) if y!=vals[0]),0)==r[s+'_first']
    assert 1+max([i for i,y in enumerate(vals) if y!=vals[-1]],default=-1)==r[s+'_last']
    assert sum(1 for _ in itertools.groupby(vals))==r[s+'_turns']+1
ids=set()
for i,l,h in load('blocks.jsonl.gz'):
    r=g.loc[i];ids.add(i)
    check(r,'a',h,r.A);check(r,'b',l,r.B)
    assert r.earliest==min(filter(bool,[r.a_first,r.b_first]),default=0)
assert len(ids)==len(g)
for u in load('control.jsonl.gz'):
    r=ctrl.loc[u['id']];tag=u['arm']
    check(r,tag,u['steps'],g.at[u['id'],'A' if tag in 'BC' else 'B'])
    assert r[tag]==u['grade']
assert (ctrl['B-A']==ctrl['B-C']+ctrl['C-E']+ctrl['E-A']).all()
assert ctrl.A_same.sum()==ctrl.B_same.sum()==37
a=pd.read_csv(D/'token_history.csv.gz')
assert len(a)==21444 and a.write.count()==7488
summary=read('frequency')
for f in ['timing','a_phase','b_phase']:
    h=summary.query("scope=='primary' and mode=='All' and measure==@f")
    for v in h.itertuples():
        y=x[x[f]==v.level]
        assert (len(y),(y.delta==1).sum(),(y.delta==-1).sum())==(v.n,v.fixed,v.spoiled)
        net=y.groupby('uid').delta.sum()
        ns=net[net!=0].to_numpy()
        if len(ns)<=18:
            null=np.array(list(itertools.product([-1,1],repeat=len(ns))))@ns
            assert np.isclose(np.mean(abs(null)>=abs(ns.sum())),v.p)
assert x[x.b_first==2].outcome.value_counts().to_dict()=={'gain':7,'tie':25}
assert not x[(x.b_first==2)&(x.exact==1)].delta.abs().sum()
assert len(x[x.timing=='late'])==77 and len(x[x.timing=='immediate'])==363
boot=np.load(D/'bootstrap.npz')
assert np.all(boot['counts'].sum(axis=1)==211)
for r in read('contrasts').query("scope=='primary' and mode=='All'").itertuples():
    a,b=[x[x[r.measure]==phase] for phase in ['late','immediate']]
    def means(t):
        j=pd.Index(boot['tasks']).get_indexer(t.uid)
        assert j.min()>=0
        w=boot['counts'][:,j]
        return 100*(w@t.delta.to_numpy())/w.sum(axis=1)
    estimate=100*(a.delta.mean()-b.delta.mean());d=means(a)-means(b)
    assert np.isclose(estimate,r.diff_pp) and np.allclose(np.percentile(d,[2.5,97.5]),[r.lo,r.hi])
    assert np.isclose((1+(abs(d-estimate)>=abs(estimate)-1e-10).sum())/20001,r.p)
for file in ['frequency','steps','risk_sets','control_stats','contrasts','interaction','conditional']:
    z=read(file)
    for _,v in z.groupby(z.scope=='primary' if file=='contrasts' else np.zeros(len(z))):
        p=v.p.fillna(1).sort_values()
        ref=np.maximum.accumulate(np.minimum(1,p.to_numpy()*np.arange(len(p),0,-1)))
        assert np.allclose(v.loc[p.index].holm.fillna(1),ref)
h=(D/'H135_Cases.html').read_text(encoding='utf-8')
assert h.count('</script>')==1 and len(js.loads(h.split('const rows=')[1].split(';\nconst $=')[0]))==3670
audit=dict(verified=True,direct=len(g),tasks=g.uid.nunique(),primary=len(x),primary_tasks=x.uid.nunique(),controlled=len(ctrl),steps=21444,fixes=int((x.delta==1).sum()),losses=int((x.delta==-1).sum()))
(D/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
print(audit)

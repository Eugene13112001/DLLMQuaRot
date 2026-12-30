"""Independent reconstruction from the distributed subset. Requires no source trace access."""
import gzip, hashlib, json
from pathlib import Path
import orjson as js
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
def read(name):return pd.read_csv(D/name,keep_default_na=False)
def sha(b):return hashlib.sha256(b).hexdigest()
t=read('all_133.csv')
c=read('cases84.csv').set_index('case')
m=read('manifest.csv').set_index('key')
w=read('windows.csv.gz').set_index('case')
s={x['key']:x for x in map(js.loads,gzip.open(D/'branches.jsonl.gz'))}
assert len(s)==len(m)==158 and set(s)==set(t.left)|set(t.right)
assert len(t)==t.row.nunique()==133 and t.uid.nunique()==62
assert len(c)==len(w)==84 and set(c.index)==set(t.case)
assert (t.init_match==1).all() and (t.exact_action==1).all()
assert t.groupby(['mode','kind']).delta.agg(['size','sum']).values.tolist()==[[1,1],[54,2],[8,2],[70,-2]]
for k,a in s.items():
    u=m.loc[k]
    v=a['tokens']
    assert sha(js.dumps(v))==u.output and len(v)==u.length
    assert len(a['steps'])==u.n and len(a['edits'])==u.edits
    written={bl+j:y for bl,step,q,ch,tok in a['steps'] for j,y in zip(ch,tok)}
    assert v==[written[j] for j in range(len(v))]
pairs=set()
for r in t.itertuples():
    a,b=s[r.left],s[r.right]
    assert m.at[r.left,'grade']==r.goldA and m.at[r.right,'grade']==r.goldB
    assert r.delta==r.goldB-r.goldA and abs(r.delta)==1
    assert m.at[r.win_key,'grade']==1 and m.at[r.fail_key,'grade']==0
    pair=(m.at[r.win_key,'output'],m.at[r.fail_key,'output'])
    assert pair==(w.at[r.case,'right_hash'],w.at[r.case,'wrong_hash'])
    pairs.add(pair)
    x,y=a['tokens'],b['tokens']
    assert x[:r.first]==y[:r.first] and x[r.first]!=y[r.first] and r.first==w.at[r.case,'first']
    assert r.first_block==r.bl+((r.first-r.bl)//32)*32
    assert (x[r.bl:r.bl+32]==y[r.bl:r.bl+32])==bool(r.same_after_fork)
    assert a['steps'][r.ln-1][3]==[r.A] and b['steps'][r.rn-1][3]==[r.B]
    for i,j,z in [(r.ln,r.actual_ln,a),(r.rn,r.actual_rn,b)]:
        assert j>=i and z['steps'][j-1][:2]==[r.first_block,r.decision_step]
    other=[z['steps'][j-1][0] for i,z in [(r.ln,a),(r.rn,b)] for j in z['edits'] if j>i]
    assert len(other)==r.followups>0 and min(other)==r.next_block
    assert (r.first_block==r.bl and min(other)>r.bl)==bool(r.current_clean)
    assert sum(j>i for i,z in [(r.actual_ln,a),(r.actual_rn,b)] for j in z['edits'])==r.later_after_first
assert len(pairs)==84 and c.both_signs.sum()==16
for r in c.itertuples():
    z=s[r.fail_key]['tokens']
    p=next((k for k in range(1,257) if len(z)>=max(64,3*k) and all(z[-i]==z[-i-k] for i in range(1,max(64,3*k)-k+1))),0)
    assert p==r.fail_period and (len(z)==24576)==r.fail_cap
    assert r.note==t.loc[t.case==r.Index,'note'].iloc[0]
assert c.fail_cap.sum()==27 and (c.fail_period>0).sum()==19
assert set(c.index[c.endclass=='review'])=={6,63,64,75}
assert set(t[t.later_after_first==0].case)=={15}
p=np.load(D/'sampling.npz')
assert np.all(p['counts'].sum(axis=1)==62)
for rule,f in zip(['delta!=0','review==0','current_clean==1','bf_b==1','bf_b==1 and current_clean==1'],read('signs.csv').itertuples()):
    sub=t.query(rule);margins=sub.groupby('uid').delta.sum().reindex(p['uid'],fill_value=0).to_numpy()
    null=(p['signs']*margins).sum(axis=1)
    assert len(sub)==f.n and margins.sum()==f.net
    assert abs((1+(abs(null)>=abs(f.net)).sum())/20001-f.p_flip)<1e-10
tests=pd.read_csv(D/'tests.csv')
for _,z in tests.groupby(['mode','kind']):
    assert len(z)==12
    order=z.p.fillna(1).sort_values()
    for i,idx in enumerate(order.index):
        if pd.notna(z.at[idx,'p']):
            assert abs(min(1,max((12-j)*x for j,x in enumerate(order.iloc[:i+1])))-z.at[idx,'holm12'])<1e-9
            assert z.at[idx,'holm12']>=.05
for r in tests.query("mode=='both' and kind=='All'").itertuples():
    def avg(sign):
        g=t[t.delta==sign].groupby('uid')[r.feature].agg(['sum','count']).reindex(p['uid'],fill_value=0)
        return (p['counts']@g['sum'].to_numpy())/(p['counts']@g['count'].to_numpy())
    assert np.allclose(np.percentile(avg(1)-avg(-1),[2.5,97.5]),[r.lo,r.hi])
audit=dict(pairs=len(t),tasks=t.uid.nunique(),unique_outputs=len(pairs),branches=len(s),flips=int(t.fixed.sum()),losses=int(t.spoiled.sum()),checked_tests=int(tests.p.count()),isolated=int((t.followups==0).sum()),local_only=int(t.current_clean.sum()),status='OK')
print(audit)
(D/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
seq=read('sequence.csv')
assert seq.row.tolist()==t.row.tolist()
assert (seq.elsewhere>=0).all()
assert (seq.query('current_clean==1').changed_at_write!='neither').all()
ref=pd.read_csv(D/'denominators.csv')
assert len(ref)==745 and ref.delta.notna().sum()==561
assert set(ref.loc[ref.delta.abs()==1,'row'])==set(t.row)
base=ref[(ref.local==1)&(ref.free>=0)&ref.delta.notna()]
assert len(base)==151
k=base.query("mode=='K' and kind=='Pure' and response=='neither'")
q=base.query("mode=='Q' and kind=='Pure' and response=='both' and bf_first==B")
assert k.delta.value_counts().to_dict()=={1:6,0:9} and k.uid.nunique()==15
assert q.delta.value_counts().to_dict()=={1:1,0:18,-1:9} and q.uid.nunique()==27
assert sorted(q.groupby('uid').delta.sum().tolist())==[-1]*8+[0]*19
assert np.isclose(read('reference.csv').holm.min(),56/128)
assert len(read('sequence_tests.csv'))==42
view=D/'H134_Cases.html'
if view.exists():
    import re
    h=view.read_text(encoding='utf-8')
    assert set(map(int,re.findall('<article id="r([0-9]+)"',h)))==set(t.row)
    assert h.count('<script>')==h.count('</script>')==1 and h.count('data-key="')==266
    assert len(json.loads(h.split('const texts=')[1].split(';\nconst $=')[0]))==158
audit.update(graded=len(ref.dropna(subset=['delta'])),local_graded=len(base),sequence_strata=42,reference_strata=56)
(D/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')

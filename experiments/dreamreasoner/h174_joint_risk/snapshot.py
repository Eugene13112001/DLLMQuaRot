"""Use BF as reference, never impute a missing BF token's K4/V4 probability."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd,orjson as js
root=Path('out')
out=root/'h174_joint_risk'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'h144_offline'))
import inventory as v

rows=[]
for src in ['H64','H84']:
    f=root/'h172_offline'/f'{src}.csv.gz'
    assert v.sha(f.read_bytes())==js.loads((f.parent/'validation.json').read_bytes())['inputs'][f.name]
    data=pd.read_csv(f)
    idx={(a.key,a.n):a for a in data.itertuples()}
    assert len(idx)==len(data)
    for k,raw in v.rawstream(set(data.key)):
        for n,r in enumerate(v.lines(raw),1):
            a=idx.pop((k,n),None)
            if a is None:continue
            u=r['tokens'];p=r['probs'];b=r['bf_tokens'];s=r['bf_probs'];h=r['hidden']
            assert a.fingerprint==v.sha(js.dumps([u,p,b,s]))
            assert len(h)==len(r['top2_ids'])==len(r['top2_probs']) and len(h)>1
            assert h.index(a.bfpos)==s.index(max(s)) or a.bg==0
            i=h.index(a.bfpos);q=h.index(a.qpos)
            assert int(b[i]!=u[i])==a.token_bf and (i!=q)==a.order
            first=[x[0] for x in r['top2_probs']]
            alt=max(first[:i]+first[i+1:])
            d=first[i]-alt
            ids=r['top2_ids'][i];pr=r['top2_probs'][i]
            assert pr[0]>=pr[1]>=0 and (ids[0]==u[i] or abs(pr[0]-pr[1])<1e-7)
            k0=ids.index(b[i]) if b[i] in ids else -1
            upper=pr[k0] if k0>=0 else pr[1]
            lower=upper if k0>=0 else 0.
            # Strict inequalities. No credit for ties in the lower bound.
            definite=int(d>0 and upper<alt)
            possible=int(d>0 and lower<=alt and u[i]!=b[i])
            if definite:assert possible
            fi=int(np.argmax(first))
            rows.append(dict(src=src,uid=a.uid,mode=a.mode,state=a.state,key=k,n=n,gate=a.gate,block=a.block,
                count=len(h),bfpos=a.bfpos,qpos=a.qpos,top_changed=a.token_bf,rank_changed=a.order,
                token_at_q=a.token,tie_q=a.g==0,tie_bf=a.bg==0,forced_both=max(s)<=.90 and max(p)<=.90,
                recomputed_q=h[fi],top_tied=pr[0]==pr[1],same_rank=(q==fi and first.count(max(first))==1),
                bf_token=b[i],q_token=u[i],bf_leader_score=s[i],q_first=pr[0],q_second=pr[1],other=alt,
                old_rank=k0+1 if k0>=0 else 3,lower=lower,upper=upper,definite=definite,possible=possible,
                rank_gained=int(definite and k0==1),threshold_disagreement=(max(first)>.9)!=(max(p)>.9)))
    assert not idx
    print(src,len(data),flush=True)
d=pd.DataFrame(rows)
assert len(d)==56205 and not d.duplicated(['src','state','mode']).any()
d.to_csv(out/'states.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
print(d.groupby('mode')[['top_tied','rank_changed','definite','possible','threshold_disagreement']].sum())

"""Independent checks and secondary search for errors when copying a recomputed set."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,orjson as js,gzip,re,json
O=Path('out/h178_repair')
read=lambda n:pd.read_csv(O/n,dtype={'key':str},low_memory=False)
d=read('all_pairs.csv.gz');x=read('cases.csv')
inputs={}
for j in ['inputs','case_inputs','context_inputs','window_input']:
    for path,h in json.loads((O/(j+'.json')).read_text()).items():
        if path in inputs:assert inputs[path]==h
        inputs[path]=h
for f,h in inputs.items():
    with open(f,'rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==h
T=dict(map(js.loads,gzip.open(O.parent/'h161_offline/texts.jsonl.gz')))
seq=dict(map(js.loads,gzip.open(O.parent/'h160_offline/sequences.jsonl.gz')))
assert len(T)==2574 and len(set(d.A_sha)|set(d.B_sha))==1496
assert len(set(d.Adig)|set(d.Bdig))==1410 and (set(d.Adig)|set(d.Bdig))<=set(T)
assert len(d)==3744 and d.key.is_unique and d.uid.nunique()==311 and d.identical_input.all()
order=d[d.design=='order']
assert len(order)==3670 and order.state.nunique()==1944 and order.reset.sum()==2491
assert len(x)==79 and x.state.nunique()==50 and x.uid.nunique()==7 and x.pair.nunique()==23
assert (x.design=='order').all() and not x.no_follow.any()
f=read('fork_steps.csv.gz')
# Independently reconstruct intersection from the sequence of filled positions and actual committed token IDs.
with np.load(O.parent/'h176_after/blocks.npz') as data:
    blocks={k:data[k] for k in data.files}
asym=0
for r in d.itertuples():
    states=[]
    for s in 'AB':
        z=blocks[getattr(r,s+'key')];n=getattr(r,s+'n')
        p=z[z[:,0]==r.bl][0];ts=p[33:]
        states.append({tuple((j,v) for j,v in enumerate(p[1:33]) if 0<ts[j]<=i and j+r.bl>=0)
                    for i in range(n,ts.max()+1)})
        if r.key in set(x.key):
            e=int(x.loc[x.key==r.key,'end'].iloc[0])
            assert z[0,0]<=0 and max(z[:,33:].flatten()[-z[0,0]:e-z[0,0]+1])<n
            assert np.all(ts[np.arange(32)+r.bl>=0]>0)
    if bool(states[0]&states[1])!=bool(r.reset):asym+=1
assert not asym,asym
u=x[x.one_repair==1]
events=pd.read_csv(O.parent/'h176_after/events.csv.gz')
last=events[events.edit==1].groupby('key').n.max()
follow=x[['key','uid','one_repair','An','Bn','no_follow']].copy()
follow['last_A']=x.Akey.map(last)
follow['last_B']=x.Bkey.map(last)
follow['later_observed']=(follow.last_A>follow.An)|(follow.last_B>follow.Bn)
assert set(follow[~follow.later_observed].key)=={'354','2829'}
assert follow.loc[follow.one_repair==1,'later_observed'].all()
follow.to_csv(O/'subsequent.csv',index=False)
assert (len(u),u.reset.sum(),u.uid.nunique(),u.pair.nunique())==(13,8,3,5)
assert ((u.Aedits_to_first+u.Bedits_to_first)[u.reset==1]>0).all()
assert set(u[u.direct].key)=={'2129','2130','1421','2372','1425'} and u[u.direct].state.nunique()==4
assert u[u.clean].grade_flip.all() and len(u[u.clean])==10
assert (u[u.clean].delta==(u[u.clean].repairB-u[u.clean].repairA)).all()
assert f.groupby(['key','side']).offset.min().eq(0).all() and f.groupby(['key','side']).ngroups==158
assert read('tests.csv').holm.dropna().min()>.05
# Supplementary post-hoc search, independent of the shared-premise denominator.
meta=pd.read_csv(O.parent/'h165_offline/texts.csv').set_index('digest')
rows=[]
for g,txt in T.items():
    sets=list(re.finditer(r'\{\s*\d+(?:\s*,\s*\d+){3,}\s*\\?\}',txt))
    for i,p in enumerate(sets):
        S=re.findall(r'\d+',p[0])
        if len(set(S))!=len(S) or S==sorted(S,key=int):continue
        for m in sets[i+1:]:
            if m.start()-p.end()>600: break
            L=re.findall(r'\d+',m[0])
            if L==sorted(L,key=int) and len(L)==len(set(L)) and len(set(S)^set(L))<=1:
                uid=meta.at[g,'uid']
                diff=set(S)^set(L)
                label='same'
                if diff:
                    assert uid in ('aime/86','omni/3660')
                    label='missed 9' if uid=='aime/86' else 'rejected set after contradiction'
                rows.append(dict(uid=uid,digest=g,a=p.start(),b=m.start(),before=p[0],after=m[0],label=label,
                        passage=txt[max(p.start()-70,0):m.end()+140]))
                break
copies=pd.DataFrame(rows)
assert len(copies)==45 and copies.digest.nunique()==10
copies.to_csv(O/'set_review.csv',index=False)
r=d[d.key=='2640'].iloc[0]
assert r.delta==-1 and r.kind=='Pure' and r['mode']=='Q' and r.primary
assert sum([11,10,9,8,7,6,4])==55 and sum(2**j for j in [10,9,8,7,6,5,3])==2024
assert set(copies[copies.label=='missed 9'].digest)=={r.Bdig}
assert 'k=8 => a=9' in T[r.Bdig] and '4+6+7+8+10+11 = 46' in T[r.Bdig]
assert '4+6+7+8+9+10+11' in T[r.Adig]
link=read('context.csv.gz').merge(d[d.primary],on=['key','uid'])
q=link.query("width==512 and anchor=='text' and Acheck==1 and Bcheck==1 and same_numbers==0")
assert len(q)==9 and q[q.delta.abs()==1].key.tolist()==['2640']
q.to_csv(O/'different_mentions.csv',index=False)
# Include complete texts of source comparisons for private semantic re-review.
with gzip.open(O/'review_texts.jsonl.gz','wb') as stream:
    keys=set(x.Adig)|set(x.Bdig)|set(q.Adig)|set(q.Bdig)|set(copies.digest)
    for k in sorted(keys):stream.write(js.dumps([k,T[k]])+b'\n')
summary=dict(inputs=len(inputs),all_rows=len(d),order=len(order),value=len(d)-len(order),texts=1410,expanded_texts=len(T),tasks=d.uid.nunique(),
              independent_rejoin_disagreements=asym,shared=len(x),one_repair=len(u),review_texts=len(keys),
              marker_pairs=len(q),matched_sets=len(copies),seed=17801)
(O/'validation.json').write_text(json.dumps(summary,indent=2))
print(summary)

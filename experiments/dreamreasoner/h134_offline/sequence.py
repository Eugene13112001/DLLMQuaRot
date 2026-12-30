"""Separate a next-step forecast from the actual later write."""
from pathlib import Path
import orjson,hashlib,gzip
import pandas as pd
import numpy as np
from math import comb
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,keep_default_na=False)
def save(t,name):t.to_csv(D/name,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
t=read('all_133.csv')
if not (D/'current.csv.gz').exists():
    f=D.parent/'h133_offline/readable.csv'
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    assert h+'  readable.csv' in (f.parent/'SHA256.txt').read_text(encoding='utf-8-sig')
    a=pd.read_csv(f,keep_default_na=False)
    save(a[a.row.isin(t.row)],'current.csv.gz')
    (D/'readable.sha256').write_bytes((h+'  H133/readable.csv\n').encode())
cur=read('current.csv.gz').set_index('row')
s={v['key']:v for v in map(orjson.loads,gzip.open(D/'branches.jsonl.gz'))}
rec=[]
for r in t.itertuples():
    a,b=s[r.left],s[r.right]
    assert cur.at[r.row,'uid']==r.uid and cur.at[r.row,'delta']==r.delta
    def delay(stream,n,pos):
        return next(i-n for i in range(n+1,len(stream['steps'])+1) if pos in stream['steps'][i-1][3])
    x,y=[v['tokens'][r.bl:r.bl+32] for v in (a,b)]
    assert x[r.A]==r.a0 and y[r.B]==r.b0
    da=delay(b,r.rn,r.A);db=delay(a,r.ln,r.B)
    ca=int(y[r.A]!=x[r.A]);cb=int(y[r.B]!=x[r.B])
    assert (da!=1 or ca==r.a_changed) and (db!=1 or cb==r.b_changed)
    rec.append(dict(wait_a=da,wait_b=db,commit_a_changed=ca,commit_b_changed=cb,
        changed_at_write=['neither','a','b','both'][ca+2*cb],elsewhere=sum(i!=j for i,j in zip(x,y))-ca-cb,
        paired_direction='gain' if r.delta==1 else 'loss',trace_pair_count=int((t.case==r.case).sum())))
g=pd.concat([t,pd.DataFrame(rec)],axis=1)
save(g,'sequence.csv')
res=[]
for label,h in [('all',g),('clean',g[g.current_clean==1]),('unique_clean',g[(g.current_clean==1)&(g.trace_pair_count==1)&(g.review==0)]),('single_sign_clean',g[(g.current_clean==1)&(~g.both_signs)&(g.review==0)])]:
    for k,z in h.groupby(['mode','kind','response','changed_at_write']):
        d=z.groupby('uid').delta.sum()
        # Exact two-sided sign-flip tail probability, retaining all observations per task.
        counts={0:1}
        for v in d:
            old=counts;counts={}
            for n,m in old.items():
                for x in (n+v,n-v):counts[x]=counts.get(x,0)+m
        p=sum(y for x,y in counts.items() if abs(x)>=abs(d.sum()))/2**len(d)
        res.append(dict(scope=label,mode=k[0],kind=k[1],response=k[2],committed=k[3],tasks=len(d),n=len(z),fixed=z.fixed.sum(),spoiled=z.spoiled.sum(),p_raw=p,rows=' '.join(map(str,z.row))))
tests=pd.DataFrame(res);order=tests.p_raw.sort_values()
tests.loc[order.index,'holm']=np.minimum(1,np.maximum.accumulate(order.values*np.arange(len(order),0,-1)))
save(tests,'sequence_tests.csv')
z=g[g.current_clean==1]
print(pd.crosstab(g.response,g.changed_at_write))
print(pd.crosstab(z.changed_at_write,z.delta))
print(z[z.response=='neither'][['row','wait_a','wait_b','commit_a_changed','commit_b_changed','trace_pair_count']])
print(tests[['scope','mode','kind','response','committed','fixed','spoiled','p_raw','holm']].sort_values('p_raw').head(6))
print(len(tests),g.groupby(['mode','kind']).trace_pair_count.size())
# Restore denominators from H133 before interpreting the exploratory conditional pattern.
if not (D/'denominators.csv').exists():
    f=D.parent/'h133_offline/events.csv'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==orjson.loads((D/'sources.json').read_bytes())['H133/events.csv']
    ref=pd.read_csv(f)
    save(ref[['row','uid','mode','kind','goldA','goldB','delta','response','local','free','bf_first','B']],'denominators.csv')
ref=pd.read_csv(D/'denominators.csv')
base=ref[ref.delta.notna()]
clean=base[(base.local==1)&(base.free>=0)]
assert set(clean[clean.delta!=0].row)==set(g[g.current_clean==1].row)
def describe(v):
    d=v.groupby('uid').delta.sum()
    mass={0:1}
    for b in d[d!=0].astype(int):
        prev=mass;mass={}
        for x,h in prev.items():
            for j in (x-b,x+b):mass[j]=mass.get(j,0)+h
    return dict(n=len(v),tasks=len(d),fixed=int((v.delta==1).sum()),spoiled=int((v.delta==-1).sum()),
            unchanged=int((v.delta==0).sum()),p_flip=sum(h for x,h in mass.items() if abs(x)>=abs(d.sum()))/sum(mass.values()))
data=[]
for scope,u in [('graded',base),('clean',clean),('clean_bf',clean[clean.bf_first==clean.B])]:
    for (q,k),v in u.groupby(['mode','kind']):
        for name,a in [('all',v),*v.groupby('response')]:
            data.append(dict(scope=scope,mode=q,kind=k,response=name,**describe(a)))
out=pd.DataFrame(data)
order=out.p_flip.sort_values()
out.loc[order.index,'holm']=np.minimum(1,np.maximum.accumulate(order.values*np.arange(len(order),0,-1)))
save(out,'reference.csv')
print(out[(out.scope=='clean') & out.response.isin(['neither','all'])].to_string(index=False))
print(len(clean),len(out),out.holm.min())

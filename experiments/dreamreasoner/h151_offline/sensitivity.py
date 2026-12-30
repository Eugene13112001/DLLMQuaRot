from pathlib import Path
import numpy as np,pandas as pd,os
os.chdir(Path(__file__).parent)
B=Path('../h150_offline')
g=pd.read_csv(B/'checks.csv.gz')
b=pd.read_csv(B/'blocks.csv.gz').groupby('tag').block.min()
a=pd.read_csv('cases.csv').set_index('tag')
p=pd.read_csv('pairs.csv').merge(a[['stage','uid']],left_on='tag',right_index=True)
g['pure']=(g.label==2).astype(int)
g['mixed']=(g.label==3).astype(int)
g['ix']=((g.block-g.tag.map(b))//32).astype(int)
g['unit']=1
gg=g.groupby(['tag','ix'])[['unit','v','pure','mixed']].sum()
cache={}
for k in a.index:
 data=np.zeros((800,4))
 if k in gg.index.levels[0]:
    u=gg.loc[k]
    data[u.index]=u
 cache[k]=np.vstack([np.zeros((1,4)),data.cumsum(0)])
refs=a[a.loss==0]
rows=[]
for k,r in a[a.reason.notna()].iterrows():
 i=int((r.block-b[k])//32)
 cand=refs[(refs.q==r.q)&(refs.bench==r.bench)&(refs.bf_len.between(r.bf_len*.5,r.bf_len*2))&(refs.length>=b.reindex(refs.index)+(i+1)*32)]
 for j in [0,4,8,16]:
    for c in [k]+list(cand.index):
        y=cache[c][i]-cache[c][max(i-j,0) if j else 0]
        rows.append(dict(tag=k,uid=r.uid,q=r.q,stage=r.stage,window=j,ref=c,loss=int(k==c),dist=abs(np.log2(a.at[c,'bf_len']/r.bf_len)),**dict(zip(['n','v','pure','mixed'],y))))
x=pd.DataFrame(rows)
x.to_csv('alternate_controls.csv.gz',index=False)
out=[];paired=[]
for (stage,j),t in x.groupby(['stage','window']):
 for q in ['K','Q','both']:
    w=t if q=='both' else t[t.q==q]
    for metric in ['v','pure','mixed']:
        m=w[w.n>0].copy()
        m['rate']=100*m[metric]/m.n
        losses=m[m.loss==1].set_index('tag')
        c=m[m.loss==0].groupby('tag').rate.mean()
        s=losses.rate-c.reindex(losses.index)
        out.append(dict(stage=stage,q=q,window=j,metric=metric,n=s.count(),difference=s.mean(),median=s.median(),higher=sum(s>0),lower=sum(s<0)))
        if q!='both' or j not in [0,8]:continue
        mapping=p.set_index('tag').control
        u=m[(m.loss==0)&(m.tag.map(mapping)==m.ref)].set_index('tag')
        d=(losses.rate-u.rate).dropna()
        # Flip jointly for any matched sets that share an underlying task across quantizers.
        links={tag:{a.at[tag,'uid'],a.at[mapping[tag],'uid']} for tag in d.index}
        sets=[]
        for tag,group in links.items():
            shared=[s for s in sets if s&group]
            for subset in shared:sets.remove(subset);group=group|subset
            sets.append(group)
        dif=np.array([sum(d[tag] for tag,link in links.items() if link&s) for s in sets])
        n=len(dif);null=np.array([0.])
        for val in dif:null=np.r_[null+val,null-val]
        pv=(np.abs(null)>=abs(d.sum())-1e-10).mean()
        paired.append(dict(stage=stage,metric=metric,window=j,matched=len(d),clusters=n,diff=d.mean(),p=pv))
z=pd.DataFrame(paired);v=z.p.to_numpy();ix=v.argsort()
z['holm']=np.minimum(1,np.maximum.accumulate(v[ix]*np.arange(len(v),0,-1)))[np.argsort(ix)]
z.to_csv('joint_pairs.csv',index=False)
s=pd.DataFrame(out);s.to_csv('all_controls.csv',index=False)
print(z.round(4).to_string(index=False))
print(s.query('stage=="reason" and metric=="v"').round(3).to_string(index=False))

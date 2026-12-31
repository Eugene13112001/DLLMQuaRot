"""Remove both contenders from the residual diagnostic to check mathematical coupling."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js,hashlib,gzip
O=Path('out/h171_offline')
g=pd.read_csv(O/'gates.csv.gz')
root=next((Path.home()/'Downloads').glob('dream_h35_bf*'))
src=pd.read_csv(O.parent/'h169_offline/coverage.csv').query("src=='H35'")
records=[]
for r in src.itertuples():
    raw=(root/(r.key+'.jsonl.gz')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r.sha
    for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
        a=js.loads(line)
        if not a['swap'] or len(a['hidden'])<4:continue
        h=a['hidden'];i=h.index(a['q'][0]);j=h.index(a['chosen'][0])
        b=np.array(a['bf_probs'])*100
        q=np.array(a['probs'])*100-b;l=np.array(a['local_probs'])*100-b
        keep=np.ones(len(b),bool);keep[[i,j]]=False
        records.append(dict(key=r.key,n=n,rest_relative=q[keep].std()-l[keep].std(),
           rest_common=abs(q[keep].mean())-abs(l[keep].mean()),pair=abs(q[i]-q[j])-abs(l[i]-l[j]),
           same_pair=int(all(a['tokens'][k]==a['bf_tokens'][k] for k in (i,j)))))
s=g.merge(pd.DataFrame(records),on=['key','n'],validate='1:1')
assert len(s)==len(g[(g['swap']==1)&(g['size']>=4)])
s.to_csv(O/'leave_two_out.csv.gz',index=False,compression={'method':'gzip','mtime':0})
rows=[];rng=np.random.default_rng(17102)
def compare(scope,m,k,a):
    a=a.dropna()
    if len(a)<8:return
    v=a.values;null=(rng.integers(2,size=(50000,len(v)),dtype=np.int8)*2-1)@v
    p=(1+sum(abs(null)>=abs(v.sum())-1e-10))/50001
    lo,hi=np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975])
    rows.append(dict(scope=scope,mode=m,metric=k,n=len(v),mean=v.mean(),lo=lo,hi=hi,p=p))
for m,z in s.groupby('mode'):
    for scope,y in [('all',z),('Pure',z[z.same_pair==1]),('Mixed',z[z.same_pair==0]),('untied',z[z.untied==1])]:
        for col in ['gain_relative','rest_relative','rest_common','pair']:
            p=y[y.net!=0].groupby(['uid','net'])[col].mean().unstack()
            if 1 in p and -1 in p:compare(scope,m,col,p[1]-p[-1])
    d=g[g['mode']==m]
    for scope,u in [('all_gates',d),('untied_gates',d[d.untied==1])]:
        t=u[(abs(u.gain_common)>1e-9)&(abs(u.gain_relative)>1e-9)&(u.gain_common*u.gain_relative<0)]
        j=t.groupby(['uid',t.gain_relative>0]).net.mean().unstack()
        compare(scope,m,'opposing',100*(j[True]-j[False]))
t=pd.DataFrame(rows)
p=t.p.sort_values()
t.loc[p.index,'holm']=(p*np.arange(len(t),0,-1)).cummax().clip(upper=1)
t.to_csv(O/'robust.csv',index=False)
print(len(s),t[t.scope.isin(['all','all_gates'])].round(5).to_string(index=False))

from pathlib import Path
import pandas as pd,numpy as np,zipfile,os,io,hashlib,gzip,json
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
B=Path('../h150_offline')
tk=Tokenizer.from_file(str(B/'tokenizer.json'))
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
x=pd.read_csv('cases.csv')
rows=[]
for r in x[x.reason.notna()].itertuples():
 k=r.tag;a=int(r.anchor);t=T[k];l=int(r.last)
 for n,line in enumerate(gzip.decompress(z.read('source/'+k+'.jsonl.gz')).splitlines(),1):
    e=json.loads(line)
    if type(e)==list:b,s,_,_,c,h,tok,p=e[:8]
    else:b,s,c,h,tok,p=[e[w] for w in ['block','step','chosen','hidden','tokens','probs']]
    if b+31<a or b>l:continue
    for i in range(a,l+1):
        if i-b not in h:continue
        pos=h.index(i-b);chosen=i-b in c
        assert not chosen or t[i]==tok[pos]
        gap=sorted(p,reverse=True)
        rows.append(dict(tag=k,uid=r.uid,q=r.q,stage=r.stage,block=b,n=n,step=s,abs_pos=i,commit=chosen,first=i==a,final=t[i],token=tok[pos],surface=tk.decode([tok[pos]]),p=p[pos],top=max(p),gap=gap[0]-gap[1] if len(p)>1 else np.nan,rank=1+sum(j>p[pos] for j in p),writes=len(c),hidden=len(h)))
y=pd.DataFrame(rows)
assert len(y[y.commit])==int((x['last']-x.anchor+1).sum())
y.to_csv('forecasts.csv',index=False)
w=y[y['first']].copy()
w['revised']=w.token.ne(w.final)
a=w[w.commit].merge(w.groupby('tag').agg(earlier_different=('revised','max'),steps=('n','size')).reset_index())
a['gate_reason']=np.select([a.writes>1,a.hidden==1,a.top>.60,a.gap>.02],['multi','last','confidence','gap'],'check')
a.to_csv('at_commit.csv',index=False)
print(a[['tag','surface','p','steps','earlier_different','gate_reason']].round(2).to_string(index=False))
print(a.groupby('stage').p.median())

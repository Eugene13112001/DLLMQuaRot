"""Look for confident reversals without requiring a BF16 gate."""
from pathlib import Path
import pandas as pd,numpy as np,zipfile,os,gzip,orjson,hashlib
from tokenizers import Tokenizer
os.chdir(Path(__file__).parent)
B=Path('../h150_offline');tk=Tokenizer.from_file(str(B/'tokenizer.json'))
digit=set(tk.encode(str(i),add_special_tokens=False).ids[0] for i in range(10))
assert len(digit)==10 and {tk.decode([i]) for i in digit}==set('0123456789')
x=pd.read_csv('cohort.csv');z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]] for i,k in enumerate(f['tags'])}
out=[];events=[]
for ix,r in enumerate(x.itertuples()):
 k=r.tag;t=T[k];raw=z.read('source/'+k+'.jsonl.gz')
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 prev=None
 for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
    e=orjson.loads(line)
    if type(e)==list:b,s,_,_,c,h,tok,p=e[:8]
    else:b,s,c,h,tok,p=[e[w] for w in ['block','step','chosen','hidden','tokens','probs']]
    if b!=prev:
        prev=b;cache={};out.append([k,b,0,0,0,0,0,0,0,0,0])
    cm=set(c)
    for i,token,prob in zip(h,tok,p):
        if b+i<0 or b+i>=r.length:continue
        if i not in cm:
            if token in digit and prob>=.7 and (i not in cache or prob>cache[i][0]):cache[i]=(prob,token,s)
            continue
        assert t[b+i]==token
        a=out[-1];a[2]+=1
        if token not in digit:continue
        a[3]+=1
        if i in cache:
            pr,old,step=cache[i]
            for j,th in enumerate([.70,.80,.90]):
                if pr>=th:
                    a[4+j*2]+=1
                    if old!=token:a[5+j*2]+=1
            if token!=old:
                events.append((k,b,b+i,step,s,pr,prob,tk.decode([old]),tk.decode([token]),len(c)))
                if prob>=.9:a[10]+=1
 if ix%100==0:print(ix,len(events),flush=True)
d=pd.DataFrame(out,columns='tag block tokens digits eligible70 flips70 eligible80 flips80 eligible90 flips90 strong_commit'.split())
assert (d.groupby('tag').tokens.sum().reindex(x.tag).to_numpy()==x.length).all()
d.to_csv('digit_blocks.csv.gz',index=False)
pd.DataFrame(events,columns='tag block position peak_step commit_step peak_conf commit_conf old new written'.split()).to_csv('digit_flips.csv',index=False)
print(d.drop(columns=['tag','block']).sum())

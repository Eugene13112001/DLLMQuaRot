from pathlib import Path
import pandas as pd,numpy as np,zipfile,os,gzip,orjson,hashlib
os.chdir(Path(__file__).parent)
B=Path('../h150_offline');D=Path.home()/'Downloads/dream_aime89_native_bf16_arithmetic_v1'
f=np.load(B/'tokens.npz');ids=f['ids'];o=f['offset']
T={k:ids[o[i]:o[i+1]].tolist() for i,k in enumerate(f['tags'])}
z=zipfile.ZipFile(Path.home()/'Downloads/h115_full.zip')
x=pd.read_csv('cohort.csv')
def steps(raw):
 for line in gzip.decompress(raw).splitlines():
    d=orjson.loads(line)
    if type(d)==list:b,s,_,_,c,h,t,p=d[:8]
    else:b,s,c,h,t,p=[d[w] for w in ['block','step','chosen','hidden','tokens','probs']]
    yield (b,s,sorted((i,t[h.index(i)]) for i in c))
rows=[];missing=[]
for r in x[x.bench=='aime'].itertuples():
 k=r.tag;stem=r.uid.split('/')[1]+'_bf16_control'
 ref=orjson.loads((D/(stem+'.json')).read_bytes())
 if ref['correct']!=1 or len(ref['token_ids'])!=r.bf_len:
    missing.append(k);continue
 tt=ref['token_ids'];t=T[k];raw=(D/(stem+'.jsonl.gz')).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==ref['trace_sha256']
 m=next((i for i,(l,h) in enumerate(zip(t,tt)) if l!=h),min(len(t),len(tt)))
 first=None
 for i,(u,v) in enumerate(zip(steps(z.read('source/'+k+'.jsonl.gz')),steps(raw)),1):
    if u!=v:
        first=(i,u[0],v[0],str(u[2]),str(v[2]));break
 if first is None:first=(None,None,None,None,None)
 rows.append((k,r.uid,r.quant,r.loss,r.length,r.bf_len,m,*first))
df=pd.DataFrame(rows,columns='tag uid q loss length bf_len identical_tokens pass_id native_block bf_block committed_k4v4 committed_bf'.split())
df.to_csv('reference.csv',index=False)
print('missing',missing)
print(df.groupby(['q','loss']).identical_tokens.agg(['size','median']))
print(df[df.loss==1].merge(pd.read_csv('located.csv').query('stage=="reason"')[['tag','anchor']])[['tag','identical_tokens','pass_id','native_block','anchor']])

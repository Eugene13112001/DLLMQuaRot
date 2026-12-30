from pathlib import Path
import pandas as pd,numpy as np,orjson as js,gzip,hashlib,os
from tokenizers import Tokenizer
os.chdir(Path(__file__).resolve().parent)
def save(x,k):x.to_csv(k,index=False,lineterminator='\n',compression={'method':'gzip','mtime':0} if k.endswith('.gz') else None)
refs={}
def src(h,k):
 p=Path('../h%d_offline'%h)/k
 sh=hashlib.sha256(p.read_bytes()).hexdigest()
 assert sh=={l[66:]:l[:64] for l in (p.parent/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[k]
 refs[str(p)]=sh
 return p
def z(k):return pd.read_csv(src(160,k+'.csv.gz'),low_memory=False)
a=z('branches')
c=pd.read_csv(src(160,'controlled.csv'))
d=a.query("pick and conflict and not review and both_end==1 and A_cap==0 and B_cap==0 and A_loop==0 and B_loop==0 and delta==delta")
f=d[d.delta!=0]
def clean(u):return u.query('not review and both_end==1 and A_cap==0 and B_cap==0 and A_loop==0 and B_loop==0 and delta==delta')
cat=pd.read_csv(src(160,'catalog.csv')).set_index('sha')
vec=pd.concat([clean(a),clean(c)])
v=[]
for r in vec[vec.delta!=0].itertuples():
 for k in 'AB':
  h=getattr(r,k+'_sha');v.append([h,r.uid,r.mode,getattr(r,'grade'+k),r.id,r.kind,r.pick,r.conflict,cat.at[h,'digest']])
V=pd.DataFrame(v,columns='h uid mode ok id kind pick conflict digest'.split()).drop_duplicates('digest').sort_values(['uid','ok','id']).reset_index(drop=True)
V['num']=V.index

if __name__=='__main__':
 assert len(V)==219
 save(V,'index.csv')
 tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
 t=dict(map(js.loads,gzip.open(src(160,'sequences.jsonl.gz'))))
 idx=dict(zip(V.digest,V.num))
 u=pd.concat([a.assign(family='order'),c.assign(family='forced')],ignore_index=True)
 u['include']=np.select([u.A_loop+u.B_loop>0,u.A_cap+u.B_cap>0,u.both_end!=1,u.delta.isna()|u.review],['loop','cap','incomplete','ungraded'],default='rated')
 doc={}
 for h,x in t.items():
  g=cat.at[h,'digest']
  assert hashlib.sha256(js.dumps(x)).hexdigest()==g
  if g in doc:continue
  doc[g]=tk.decode(x,skip_special_tokens=False)
 with gzip.open('texts.jsonl.gz','wb') as f:
  for g,s in doc.items():f.write(js.dumps([g,s])+b'\n')
 with gzip.open('selected.jsonl.gz','wb') as f:
  for r in V.itertuples():f.write(js.dumps([r.num,t[r.h]])+b'\n')
 for k in 'AB':
  u[k+'dig']=u[k+'_sha'].map(cat.digest)
  u[k+'num']=u[k+'dig'].map(idx)
 u['aligned']=[t[x][:max(0,b)]==t[y][:max(0,b)] for x,y,b in zip(u.A_sha,u.B_sha,u.bl)]
 u['different']=[next((j for j,(i,k) in enumerate(zip(t[x],t[y])) if i!=k),min(len(t[x]),len(t[y])) if t[x]!=t[y] else -1) for x,y in zip(u.A_sha,u.B_sha)]
 u['in_block']=(u.different>=u.bl)&(u.different<u.bl+32)&(u.different>=0)
 u['primary']=(u.family=='order')&u.pick&u.conflict&u.aligned&(u.include=='rated')
 save(u,'all.csv.gz')
 print(u.groupby(['family','include']).size(),u[u.primary].groupby(['mode','kind','outcome']).size())
 print(u.query("include=='rated' and delta!=0").groupby(['family','aligned']).size())
 print(u[u.primary].groupby(['kind','in_block','outcome']).size())
 sv=pd.read_csv(src(134,'all_133.csv'))
 lookup=pd.read_csv(src(150,'traces.csv')).set_index('sha256')
 notes=pd.read_csv(src(151,'anchors.tsv'),sep='\t').set_index('tag')
 view=V.copy()
 view['tail']=[doc[g][-110:] for g in V.digest]
 view['tag']=V.h.map(lookup.tag)
 view['prior']=view.tag.map(notes.reason)
 view['hint']=V.h.map(cat.key).map(sv.drop_duplicates('fail_key').set_index('fail_key').note)
 save(view,'review.csv')
 Path('sources.json').write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))

from common import *
from tokenizers import Tokenizer
import re,unicodedata
tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
def decode(x):return tk.decode(x,skip_special_tokens=False)
def periodic(v):
 for k in range(1,min(256,len(v)//3)+1):
  m=max(64,3*k)
  if len(v)>=m and v[-m:-k]==v[-m+k:]:return k
 return 0
def boxed(t):
 s=t.split('</think>')[-1];i=s.rfind('\\boxed{')
 if i<0:return ''
 j=i+7;level=1
 while j<len(s) and level:
  level+=(s[j]=='{')-(s[j]=='}');j+=1
 return s[i+7:j-1] if not level else ''
d=get(src(157,'pairs.csv.gz')).query('change==2').reset_index(drop=True).copy()
assert len(d)==190 and d.state.is_unique and d.native.all() and d['ref'].eq('B').all()
assert (d.Lflip*d.Rflip).all()
t=get(src(123,'input/traces.csv')).set_index('key')
iv=get(src(155,'inventory.csv')); idx=dict(zip(zip(iv.archive,iv.key),iv.sha))
want=set(d.Lsha)|set(d.Rsha)
q=set(d.left_key)|set(d.right_key)
w=t.loc[sorted(q)]
assert set(w.sha)==want
v={};info=[];ins={}
for part in ['native','edits']:
 for k,u,m,source,blocks,_ in lines(src(155,part+'.jsonl.gz')):
  h=idx[part,k]
  if h not in want or h in v:continue
  out={b+j:x for b,vals,_ in blocks for j,x in enumerate(vals) if b+j>=0 and x>=0}
  z=w[w.sha==h];assert z.length.nunique()==1
  length=min(int(z.length.iloc[0]),24576)
  seq=[out[i] for i in range(length)]
  text=decode(seq);end=boxed(text);per=periodic(seq)
  assert len(seq)>=32
  info.append(dict(sha=h,key=z.index[0],uid=u,mode=m,src=z.src.iloc[0],length=length,box=end,cap=int(length==24576),closed=int('</think>' in text),period=per,edits=int(z.edits.iloc[0]),endhash=sha(js.dumps(seq)),hasbox=int(bool(end)),digits=sum(c.isdigit() for c in text)))
  v[h]=seq
assert set(v)==want
save(info,'profiles.csv')
with gzip.open('sequences.jsonl.gz','wb') as f:
 for h,x in v.items():f.write(js.dumps([h,x,decode(x)])+b'\n')
print('verified',len(v),'traces',flush=True)
profiles={z['sha']:z for z in info}
base=get(src(137,'timing.csv')).set_index('id')
prev=get(src(134,'sequence.csv')).set_index('row')
raw=get(src(157,'predictions.csv.gz'));p=raw[raw.route.str.startswith('quant_')&raw.model.eq('combined')].set_index('id')
al=get(src(157,'alignment.csv')).set_index('id')
def jac(a,b,n):
 def grams(x):return set(zip(*(x[k:] for k in range(n))))
 x,y=grams(a),grams(b)
 return len(x&y)/len(x|y) if x or y else None
def common(x,y):
 return next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)))
rows=[];flow=[];prior=[]
for _,r in d.iterrows():
 i=r.id;ha=t.at[r.left_key,'sha'];hb=t.at[r.right_key,'sha'];a,b=v[ha],v[hb];pa,pb=profiles[ha],profiles[hb]
 assert ha==(r.Lsha if r.A==r.L else r.Rsha)
 assert hb==(r.Rsha if r.A==r.L else r.Lsha)
 assert a[r.bl+r.A]==r.a_initial and b[r.bl+r.B]==r.b_initial
 assert a[r.bl+r.B]==r.b_written and b[r.bl+r.A]==r.a_written
 delta=r.goldB-r.goldA
 group='review' if r.review else 'unknown' if pd.isna(delta) else 'fix' if delta>0 else 'loss' if delta<0 else 'pass' if r.goldA else 'fail'
 assert (group in ['fix','loss'])==(r.answer_diff==1)
 lead=common(a,b); eqprior=(a[:r.bl]==b[:r.bl]);at=r.bl
 stage=base.loc[i];old=stage['row']
 if pd.notna(old) and old in prev.index:
  z=prev.loc[old]
  assert z.uid==r.uid and z.left==r.left_key and z.right==r.right_key
  prior.append(dict(id=i,row=int(old),endpoint=z.endpoint,start=z.start,note=z.note,followups=z.followups,lag=z.lag,actual_ln=z.actual_ln,actual_rn=z.actual_rn))
 o=dict(id=i,outcome=group,shaA=ha,shaB=hb,trace_pair='|'.join(sorted((ha,hb))),same_prefix=eqprior,first_diff=lead,prior_diff=sum(x!=y for x,y in zip(a[:at],b[:at])),first_relative=lead-at,
  pair_conf=(r.ptL+r.ptR)/2,conf_min=min(r.ptL,r.ptR),risk=(p.at[i,'Learly']+p.at[i,'Rearly'])/2,asym=abs(p.at[i,'Learly']-p.at[i,'Rearly']),align=abs(al.at[i,'L_26_35']-al.at[i,'R_26_35']),
  other_rate=r.third_n/(r.masks-2) if r.masks>2 else np.nan,peer_delta=abs(r.Ldp-r.Rdp),peak_gain=(r.Ldp+r.Rdp)/2,wait_max=max(r.Lwait,r.Rwait),post_conf=(r.Lnext_p+r.Rnext_p)/2,
  edits0=r.extra,identical_seq=a==b,output_pair='|'.join(sorted((pa['endhash'],pb['endhash']))),same_box=int(bool(pa['box']) and pa['box']==pb['box']),length_ratio=min(len(a),len(b))/max(len(a),len(b)),jaccard_after=jac(a[at+32:],b[at+32:],5))
 for side,item in [('A',pa),('B',pb)]:
  for key in ['src','length','cap','closed','period','edits','box','hasbox']:o[side+key]=item[key]
 for name in ['cap','closed','period','hasbox']:
  cnt=int(bool(pa[name]))+int(bool(pb[name]));o['one_'+name]=int(cnt==1);o['n_'+name]=cnt
 for step in [0,1,2,3,4,8,16,32,64,128]:
  j=at+step*32
  if min(len(a),len(b))>=j+32:
   di=sum(x!=y for x,y in zip(a[j:j+32],b[j:j+32]))
   if step<=4 or step==8:assert di==r['dist'+str(step)]
   flow.append(dict(id=i,offset=step,distance=di,jac3=jac(a[j:j+32],b[j:j+32],3)))
 for n in [32,128,512,1024]:
  if min(len(a),len(b))>=at+n:o['jac'+str(n)]=jac(a[at:at+n],b[at:at+n],3)
 rows.append(o)
df=d.merge(pd.DataFrame(rows),on='id',validate='1:1')
save(df,'cases.csv.gz');save(flow,'flow.csv');save(prior,'links134.csv')
Path('sources.json').write_text(json.dumps(refs,indent=2))
print(pd.crosstab(df.outcome,[df.n_cap,df.n_period]))
print(df.groupby('outcome').agg({'same_prefix':'sum','strict':'sum','id':'size','uid':'nunique','trace_pair':'nunique','output_pair':'nunique','same_box':'sum'}).to_string())

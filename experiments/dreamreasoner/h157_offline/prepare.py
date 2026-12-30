from common import *
from tokenizers import Tokenizer
import re,unicodedata
tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
d=get(src(154,'pairs.csv.gz')).query('conflict').reset_index(drop=True)
b=get(src(155,'pairs.csv.gz')).set_index('id').loc[d.id].reset_index()
assert len(d)==718==d.state.nunique() and d.uid.nunique()==259
for k in ['L','R','state','kind','uid','mode','visible','Ltext','Rtext','left_gain']:assert d[k].equals(b[k]),k
for k in ['left','right']:d[k+'_key']=b[k]
d['bench']=d.uid.str.split('/').str[0];d['domain']=np.where(d.bench=='lcb','LCB','Math')
d['nondigit']=~d.left.fillna('').str.contains(r'\d')&~d.right.fillna('').str.contains(r'\d')
d['fold']=d['14201']
d['clean_gain']=d.left_gain.where(d.review==0)
d['strict_gain']=d.clean_gain.where(d.strict)
# predecision activations in original BF16 representation, left then right
arr=np.load(src(142,'vectors.npy'),allow_pickle=False)[d.slot]
arr[d.A>d.B]=arr[d.A>d.B,::-1].copy()
x=(arr.astype('uint32')<<16).view('f')
for j,l in enumerate([8,17,26,35]):
 for z,s in enumerate('LR'):
  assert np.allclose(np.log(np.linalg.norm(x[:,z,j],axis=1)),d[s+'norm'+str(l)],atol=2e-6)
 y=x[:,:,j]/np.linalg.norm(x[:,:,j],axis=-1,keepdims=True)
 assert np.allclose((y[:,0]*y[:,1]).sum(1),d['cos'+str(l)],atol=2e-6)
np.save('vectors.npy',arr,allow_pickle=False)
# join trajectories by their original SHA, including aliases in H115
iv=get(src(155,'inventory.csv'));u=get(src(123,'input/traces.csv')).set_index('key')
m=dict(zip(zip(iv.archive,iv.key),iv.sha))
want=set(u.loc[list(set(b.left)|set(b.right))].sha)
assert want<=set(m.values())
tapes={}
for part in ['native','edits']:
 for k,uid,mode,origin,blocks,_ in lines(src(155,part+'.jsonl.gz')):
  h=m[part,k]
  if h in want:tapes[h]={bl:ids for bl,ids,t in blocks}
assert len(tapes)==len(want)
print(len(tapes),'traces',flush=True)
rows=[];ex=[];w=d.set_index('id')
def sig(t):
 return re.findall(r'\d+|[=<>≤≥≠±÷+−*/^%-]|\b(?:no|not|never|cannot|none|true|false|if|unless|except|only|all|any|each|and|or|must|possible|impossible|return|break|continue|for|while|else|elif|odd|even|positive|negative|zero|less|more|least|most|exactly)\b',t.lower())
def norm(t):return re.sub(r'\s+','',unicodedata.normalize('NFC',t))
def decode(x):return tk.decode([v for v in x if v>=0],skip_special_tokens=False)
for i,x,y in lines(src(137,'blocks.jsonl.gz')):
 if i not in w.index:continue
 r=w.loc[i];h,t,p=x[0][:3]
 assert x[0][:3]==y[0][:3] and x[0][3]==[r.A] and y[0][3]==[r.B]
 assert sha(js.dumps([r.uid,r['mode'],int(r.bl),int(r.A),int(r.B),x[0][:3]]))==r.state
 o=dict(id=i);paths={}
 for tr,arm in [(r.left_key,x),(r.right_key,y)]:
  a=arm[0][3][0];side='L' if a==r.L else 'R';wait='R' if side=='L' else 'L'
  j=r[wait];pos=h.index(j);hh,tt,pp=arm[1][:3];k=hh.index(j)
  assert t[pos]==r['tok'+wait] and np.isclose(p[pos],r['pt'+wait])
  assert set(hh)==set(h)-{a} and arm[0][4]==[t[h.index(a)]]
  flip=tt[k]!=t[pos];assert flip==r[wait+'early']
  o[wait+'next_p']=pp[k];o[wait+'next_id']=tt[k];o[wait+'dp']=pp[k]-p[pos]
  o[wait+'stable_dp']=pp[k]-p[pos] if not flip else None
  o[side+'other']=sum(tt[hh.index(v)]!=t[h.index(v)] for v in h if v not in (a,j))
  path=tapes[u.at[tr,'sha']];paths[side]=path
  assert all(path[r.bl][z]==val for _,_,_,ch,wr,_ in arm for z,val in zip(ch,wr)),i
  assert path[r.bl][j]==r[wait+'after']
  o[side+'sha']=u.at[tr,'sha']
  o[side+'observed']=decode(path[r.bl])
  assert o[side+'observed']==r[side+'text'],(i,side)
 a1,a2=paths['L'],paths['R']
 for z in [0,1,2,3,4,8]:
  left=a1.get(r.bl+32*z);right=a2.get(r.bl+32*z)
  if left is None or right is None or (z and min(left+right)<0):continue
  dist=sum(k!=l for k,l in zip(left,right))
  o['dist'+str(z)]=dist;o['div'+str(z)]=int(dist>0)
  if z<=2:o['sig'+str(z)]=int(sig(decode(left))!=sig(decode(right)))
 s1,s2=r.Ltext,r.Rtext
 o['content']='same_ids' if not o['div0'] else 'format' if norm(s1)==norm(s2) else 'marker' if sig(s1)!=sig(s2) else 'other_text'
 o['Lmarkers']=json.dumps(sig(s1),ensure_ascii=False);o['Rmarkers']=json.dumps(sig(s2),ensure_ascii=False)
 o['pair_type']='both' if r.Learly and r.Rearly else 'only_L' if r.Learly else 'only_R' if r.Rearly else 'neither'
 rows.append(o);ex.append([i,x,y,[[z,a1.get(r.bl+32*z),a2.get(r.bl+32*z)] for z in [0,1,2,3,4,8]]])
assert len(rows)==len(d)
with gzip.open('audit.jsonl.gz','wb') as f:
 for v in ex:f.write(js.dumps(v)+b'\n')
d=d.merge(pd.DataFrame(rows),on='id',validate='1:1')
assert (d.div0==d.local).all() and (d.Lother==b.Lspill).all() and (d.Rother==b.Rspill).all()
assert (d.dist0==d.Lflip+d.Rflip+d.third_n).all()
d['change']=d.Learly+d.Rearly;d['any_change']=d.change.gt(0).astype(int)
d['any_write']=(d.Lflip+d.Rflip).gt(0).astype(int)
d['dir1']=d.Learly-d.Rearly;d['dirW']=d.Lflip-d.Rflip
d['other_dir']=np.sign(d.Lother-d.Rother)
d['answer_diff']=d.clean_gain.abs()
d['marker']=d.sig0
save(d,'pairs.csv.gz')
Path('sources.json').write_text(json.dumps(refs,indent=2))
print(d.groupby(['mode','kind']).agg({'id':'size','change':'sum','div1':'count','strict_gain':'count'}))

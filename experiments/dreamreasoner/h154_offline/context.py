from scan import *
from tokenizers import Tokenizer
import re
iv=pd.read_csv('inventory.csv')
s=pd.read_csv(src(152,'states.csv.gz'))
v=s[s.slot>=0].sort_values('slot').reset_index(drop=True)
h=pd.concat([pd.read_csv(src(130,'dataset.csv.gz')),pd.read_csv(src(132,'pairs.csv')).iloc[476:]]).reset_index(drop=True)
for k in 'uid mode A B kind bl step'.split():assert (h[k]==v[k]).all(),k
v['masks']=h.masks
tk=Tokenizer.from_file(str(src(100,'tokenizer.json')))
v['key']=h.key;v['n']=h.n
w={k:g for k,g in v.groupby('key')}
obs=pd.read_csv('observed.csv.gz',usecols=['key','n','L','R','tokL','tokR'])
obs={k:{i:(l,r,a,b) for i,l,r,a,b in g[['n','L','R','tokL','tokR']].itertuples(index=False)} for k,g in obs.groupby('key')}
def dec(ids):return tk.decode(ids,skip_special_tokens=False)
def line(vals,h,t,L,R,prev,full=False):
 def check(j):
  raw=dec([t[h.index(j)]])
  # Only immediately visible tokens to the left of the candidate. A hole stops the scan.
  q=j-1;prefix=[]
  while q>=0 and q in vals:prefix.append(vals[q]);q-=1
  before=dec(((prev if q<0 else [])+prefix[::-1])[-14:])
  numeric=bool(re.fullmatch(r'\s*[0-9]+\s*',raw))
  result=bool(re.search(r'(?:=|≈|⇒|\\(?:approx|equiv|implies|boxed)\s*\{?|answer\s*(?:is|:))\s*$',before,re.I))
  return [int(numeric),int(result),int(numeric and result),int(bool(re.search(r'\d',raw)))]
 out={side+k:u for j,side in [(L,'L'),(R,'R')] for k,u in zip(['digit','cue','result','hasdigit'],check(j))}
 if full:
  layout=lambda use:''.join(('[L]' if j==L else '[R]' if j==R else '·' if j in h and not use else dec([t[h.index(j)] if j in h else vals[j]])) for j in range(32))
  out.update(prefix=dec(prev[-28:]),visible=layout(False),forecast=layout(True),left=dec([t[h.index(L)]]),right=dec([t[h.index(R)]]))
 return out
def go(r):
 if r.src=='H64':tr=(H/r.key/'trace.jsonl.gz').read_bytes()
 else:
  with zipfile.ZipFile(Z) as z:tr=z.read(U+r.key+'/trace.jsonl.gz')
 assert sha(tr)==r.sha
 rows=[];extra=[];prev=[];targets={}
 if r.key in w:
  for state in w[r.key].itertuples():targets.setdefault(state.n,[]).append(state)
 for bl,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),lambda p:p[1]['block']):
  vals={}
  for n,a in g:
   h=a['hidden'];t=a['tokens'];p=a['probs']
   if n in obs.get(r.key,{}):
    L,R,ta,tb=obs[r.key][n]
    assert ta==t[h.index(L)] and tb==t[h.index(R)]
    rows.append(dict(key=r.key,n=n,**line(vals,h,t,L,R,prev)))
   for state in targets.get(n,[]):
    assert (bl,a['step'],state.a_initial,state.b_initial)==(state.bl,state.step,t[h.index(state.A)],t[h.index(state.B)])
    L,R=sorted([state.A,state.B])
    extra.append(dict(slot=state.slot,fixed=js.dumps(vals,option=js.OPT_NON_STR_KEYS).decode(),**line(vals,h,t,L,R,prev,True),**basic(h,t,p,L,R)))
   for j in a['chosen']:vals[j]=t[h.index(j)]
  prev=[vals[k] for k in sorted(vals)]
 return rows,extra
o=[];b=[]
with ThreadPoolExecutor(3) as pool:
 for i,(l,r) in enumerate(pool.map(go,iv.itertuples()),1):
  o+=l;b+=r
  if i%100==0:print('traces',i,flush=True)
assert len(b)==841 and len(o)==81803
save(o,'visible.csv.gz')
pairs=v.merge(pd.DataFrame(b),on='slot',validate='1:1',suffixes=['','_again'])
assert (pairs.masks==pairs.masks_again).all()
arr=np.load(src(142,'vectors.npy'),allow_pickle=False)
assert arr.shape==(841,2,4,4096)
reverse=pairs.A>pairs.B
arr[reverse]=arr[reverse,::-1].copy()
norm=(arr.astype('uint32')<<16).view('f')
norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
kernels={}
for idx,layer in enumerate(layers):
 a=norm[:,:,idx].reshape(-1,4096)
 kernels[str(layer)]=a@a.T
np.savez_compressed('grams.npz',**kernels)
pairs=pd.concat([pairs,geom(arr)],axis=1)
assert np.allclose(pairs.cos35,np.diagonal(kernels['35'],offset=1)[::2],atol=2e-6)
for side,pos in [('L','L'),('R','R')]:
 a=pairs.A==pairs[pos]
 for key,v1,v2 in [('flip','a_changed','b_changed'),('early','firstA','firstB'),('after','a_written','b_written'),('wait','a_wait','b_wait')]:
  pairs[side+key]=np.where(a,pairs[v1],pairs[v2])
pairs['left_gain']=np.where(pairs.A==pairs.L,-pairs.delta,pairs.delta)
pairs['right_end']=pairs.R>=24
pairs['signed']=pairs.Lflip-pairs.Rflip
pairs['signed1']=pairs.Learly-pairs.Rearly
pairs['left_after']=pairs.Lafter.map(lambda x:dec([x]))
pairs['right_after']=pairs.Rafter.map(lambda x:dec([x]))
pairs['Ltext']='';pairs['Rtext']=''
lookup=dict(zip(pairs.id,pairs.slot))
for i,x,y in map(js.loads,gzip.open(src(137,'blocks.jsonl.gz'))):
 if i not in lookup:continue
 u=lookup[i];row=pairs.loc[u]
 for steps in [x,y]:
  vals={j:k for _,_,_,ch,wr,_ in steps for j,k in zip(ch,wr)}
  assert list(steps[0][3])[0] in [row.L,row.R]
  name='Ltext' if steps[0][3]==[row.L] else 'Rtext'
  vals.update({int(k):v for k,v in js.loads(row.fixed).items()})
  pairs.at[u,name]=dec([vals[j] for j in range(32)])
save(pairs,'pairs.csv.gz')
Path('pair_inputs.json').write_text(json.dumps(refs,indent=2))
print(pairs.groupby(['mode','kind']).agg({'slot':'size','Rdigit':'sum','Rresult':'sum','right_end':'sum'}))

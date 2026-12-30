"""Locate numeric candidates with a visible relation and unresolved material to their left."""
from scan import *
from tokenizers import Tokenizer
import re
tk=Tokenizer.from_file(str(src(100,'tokenizer.json')))
def dec(ids):return tk.decode(ids,skip_special_tokens=False)
def cue(h,t,v,L,R):
 # "=" must already be present. Analyze RHS digit candidates separately when L is in the left hand side.
 known=''.join('·' if j in h else dec([v[j]]) for j in range(R))
 left=''.join('·' if j in h else dec([v[j]]) for j in range(L+1,R))
 possible=''.join(dec([t[h.index(j)] if j in h else v[j]]) for j in range(R))
 test=lambda s:bool(re.search(r'(?<![=<>!])=\s*[·\d\s.,+\-/]{0,10}$',s))
 return dict(rhs=int(test(known)),lhs_open=int(test(left)),guess_rhs=int(test(possible)))
def describe(r):
 if r.key not in need:return []
 if r.src=='H64':tr=(H/r.key/'trace.jsonl.gz').read_bytes()
 else:
  with zipfile.ZipFile(Z) as z:tr=z.read(U+r.key+'/trace.jsonl.gz')
 assert sha(tr)==r.sha
 rows=[];prev=[]
 for bl,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),lambda p:p[1]['block']):
  group=list(g);v={};found=[]
  for n,a in group:
   if n in need[r.key]:
    h,t=a['hidden'],a['tokens']
    for case,L,R in need[r.key][n]:
     z=cue(h,t,v,L,R)
     txt=lambda j:'[L]' if j==L else '[R]' if j==R else '·' if j in h else dec([v[j]])
     found.append(dict(case=case,key=r.key,n=n,L=L,R=R,uid=r.uid,mode=r.mode,bl=bl,**z,
      left=dec([t[h.index(L)]]),right=dec([t[h.index(R)]]),prefix=dec(prev[-24:]),visible=''.join(txt(j) for j in range(32))))
   for j in a['chosen']:v[j]=a['tokens'][a['hidden'].index(j)]
  prev=[v[j] for j in sorted(v)]
  for z in found:
   z['text']=dec(prev)
   z['writtenL']=dec([v[z['L']]]);z['writtenR']=dec([v[z['R']]])
   rows.append(z)
 return rows
pairs=pd.read_csv('pairs.csv.gz')
one=pd.read_csv('single_scored.csv.gz')
need={}
for typ,t in [('single',one),('pair',pairs)]:
 for r in t[t.Rdigit==1].itertuples():
  need.setdefault(r.key,{}).setdefault(r.n,[]).append((typ if typ=='single' else str(r.id),r.L,r.R))
with ThreadPoolExecutor(3) as pool:
 d=pd.DataFrame([v for rows in pool.map(describe,pd.read_csv('inventory.csv').itertuples()) for v in rows])
assert len(d)==pairs.Rdigit.sum()+one.Rdigit.sum()
s=one[one.Rdigit==1].merge(d[d.case=='single'],on=['key','n','uid','mode','L','R'],validate='1:1')
g=d[d.case!='single'].copy();g['id']=g.case.astype(int)
g=g.merge(pairs[['id','mode','kind','L','R','conflict','Ltext','Rtext','left_gain','Lflip','Rflip']],on=['id','L','R','mode'],validate='1:1')
save(s,'numeric.csv.gz');save(g,'numeric_pairs.csv')
r=[]
for typ,dat in [('observed',s),('pair',g[g.conflict])]:
 for cutoff in [0,24,28]:
  for key in ['digit','rhs','lhs_open','guess_rhs']:
   x=dat[dat.R>=cutoff]
   if key!='digit':x=x[x[key]==1]
   for tag,a in [('all',x),*x.groupby('kind')]:
    row=dict(source=typ,cutoff=cutoff,group=tag,rule=key,n=len(a),tasks=a.uid.nunique())
    if typ=='pair':row.update(left_wins=(a.left_gain>0).sum(),right_wins=(a.left_gain<0).sum(),graded=a.left_gain.count(),L_changed=a.Lflip.sum(),R_changed=a.Rflip.sum())
    else:
     for flag in [0,1]:
      b=a[a.right_first==flag];row['n'+str(flag)]=len(b);row['changes'+str(flag)]=b.changed.sum()
    r.append(row)
save(r,'numeric_groups.csv')
print(pd.DataFrame(r).query('cutoff==24 and group=="all"').to_string(index=False))

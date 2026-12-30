from common import *
if '--archive' in sys.argv:
 for s in Path('SHA256.txt').read_text(encoding='utf8').splitlines():assert sha(Path(s[66:]).read_bytes())==s[:64],s[66:]
else:
 for fn in ['sources.json','more_sources.json','anchor_sources.json']:
  for k,h in js.loads(Path(fn).read_bytes()).items():
   i,name=k.split('/',1);assert sha(src(int(i),name).read_bytes())==h
def read(n):return get(n+'.csv.gz')
cat=get('catalog.csv').set_index('sha');assert cat.index.is_unique and len(cat)==2687
seq=dict(lines('sequences.jsonl.gz'))
for h,r in cat.iterrows():
 v=seq[h];assert len(v)==r.length and sha(js.dumps(v))==r.digest
 if r.period:
  u=v[r.onset:];assert len(u)>=max(64,r.period*3) and u[r.period:]==u[:-r.period]
  assert not r.onset or v[r.onset-1]!=v[r.onset-1+r.period]
print('Checked 2687 sequences and terminal periods',flush=True)
for name in ['events','hidden','arms']:
 a=read(name)
 for r in a[a.span.notna()].itertuples():
  i,j,n=int(r.pos),int(r.ref),int(r.span);x=seq[r.sha]
  assert x[i]==r.new and r.change==int(r.old!=r.new)
  if n:
   l=min(n-1,int(r.offset))
   assert j+n-l<=r.bl and i-l>=r.bl and x[i-l:i-l+n]==x[j-l:j-l+n]
  else:assert j==-1
  if n>=4 and r.old_span<4:
   prior=np.asarray(x[:int(r.bl)],dtype='<i').tobytes()
   for start in range(max(int(r.bl),i-3),min(int(r.bl)+29,i+1,len(x)-3)):
    v=x[start:start+4];v[i-start]=int(r.old)
    q=np.array(v,dtype='<i').tobytes();j=prior.find(q)
    while j>=0:
     assert j%4!=0
     j=prior.find(q,j+1)
 print('Checked',name,len(a),flush=True)
b=read('branches')
s=b[b.pick&b.conflict&b.same_prefix.eq(1)&b.preloop.eq(0)]
assert len(b)==3670 and len(s)==1549 and len(s[s.delta.notna()])==1160
a=(s.A_change==1)&(s.A_span>=4)&(s.A_old_span<4)
z=(s.B_change==1)&(s.B_span>=4)&(s.B_old_span<4)
f=s[a!=z].copy()
assert len(f)==105 and f.delta.count()==69
sign=np.where(a.loc[f.index],-1,1)
for field,pos,neg in [('delta',5,13),('loop_delta',7,9)]:
 v=sign*f[field]
 assert (v==1).sum()==pos and (v==-1).sum()==neg
 from itertools import product
 g=v.groupby(f.uid).sum();g=g[g!=0].values
 exact=np.mean([abs(g@row)>=abs(g.sum()) for row in product((-1,1),repeat=len(g))])
 t=get('tests.csv').query('cohort=="primary" and group=="all" and rule=="return4"')
 assert np.isclose(exact,t[t.label==('gain' if field=='delta' else 'loop_gain')].p.iloc[0])
p=read('precursor').query('source=="events" and returned==1')
assert len(p)==12231 and p.soon.sum()==48
assert (p.motif*p.soon).sum()==14
assert (p[p.duplicates>0].soon.sum(),p[p.duplicates==0].soon.sum())==(33,15)
for r in p.itertuples():
 b=int(r.bl);x=seq[r.sha];assert b>=128
 assert len({tuple(x[i:i+8]) for i in range(b-128,b-7)})==121-r.duplicates
 assert r.soon==int(r.period>0 and b+32<=cat.at[r.sha,'onset']<b+256)
q=read('casebook');assert len(q)==179 and q.controlled.sum()==74 and q.returned.sum()==110
assert sorted(q.query('controlled==1 and returned==1').delta.tolist())==[-1,-1,-1,0,1]
print('Verified 105 branch comparisons, 74 fixed-order controls, signed tests and 12231 returns')

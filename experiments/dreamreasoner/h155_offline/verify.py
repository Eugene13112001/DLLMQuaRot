from common import *
from html.parser import HTMLParser
if '--archive' in sys.argv:
 for line in Path('SHA256.txt').read_text().splitlines():
  assert sha(Path(line[66:]).read_bytes())==line[:64]
 class Parser(HTMLParser):
  def __init__(self):super().__init__();self.counts=Counter()
  def handle_starttag(self,k,attrs):self.counts[k]+=1
 p=Parser();p.feed(Path('H155.html').read_text(encoding='utf8'))
 assert p.counts['details']==2310 and p.counts['summary']==2310
else:
 for f in ['native_inputs.json','edits_inputs.json','pair_inputs.json']:
  for k,h in json.loads(Path(f).read_text()).items():
   i,n=k.split('/',1)
   assert sha(src(int(i),n).read_bytes())==h
 sha_tok=sha(src(150,'tokenizer.json').read_bytes())
 assert sha_tok=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
inv=get('inventory.csv')
assert inv.sha.nunique()==inv.primary.sum()==2687 and inv.uid.nunique()==926 and inv.steps.sum()==8676850
assert inv.usable.sum()==127444
for name in ['native','edits']:
 c=get(name+'_catalog.csv').set_index('key')
 keys=set()
 for key,u,q,s,bl,e in lines(name+'.jsonl.gz'):
  assert key not in keys and len(e)==c.at[key,'usable']
  keys.add(key)
  assert all(len(ids)==len(order)==32 for _,ids,order in bl)
 assert keys==set(c.index)
 z=get(name+'_timeline.csv.gz')
 assert np.array_equal(z.error,(z.value!=z.expected).astype(int))
 assert (z.timing.eq('before')==z.operand_gap.gt(0)).all()
 assert len(get(name+'_checks.csv.gz'))==c.usable.sum()
a=pd.read_csv('cases.csv',keep_default_na=False,dtype=str)
import re
for r in a.itertuples():
 m=re.fullmatch(r'(\d+)\s*([*×+−\-]|\\times|\\cdot)\s*(\d+)\s*=\s*(.*)',r.pattern.replace('·',r.operand,1)[:-1])
 x,op,y,p=m.groups();x=int(x);y=int(y)
 v=str(x+y if op=='+' else x-y if op in '-−' else x*y)
 assert v==r.result and r.truth==v[len(p)] and v.startswith(p.replace('−','-'))
 assert (r.prior==r.truth)+int(r.delta)==(r.post==r.truth)
 assert r.operand==r.operand_end if r.first=='left' else r.prior==r.written
 assert (int(r.R)>=24)==(r.end=='True')
l=a[a['first']=='left']
assert len(l)==258 and (l.prior==l.truth).sum()==147 and (l.post==l.truth).sum()==252
assert len(a)==366 and len(l[l.end=='True'])==106
s=get('pairs.csv.gz')
assert s.state.is_unique and len(s)==1944
assert np.allclose(np.where(s.L==s.A,s.goldA-s.goldB,s.goldB-s.goldA),s.left_gain,equal_nan=True)
m=s[s.conflict]
assert len(m)==1622 and m.uid.nunique()==307
assert m.end.sum()==430 and (m.end&m.digit).sum()==73
assert (m.end&(m.left_gain==1)).sum()==23 and (m.end&(m.left_gain==-1)).sum()==30
assert ((m.left_gain.abs()==1)&m.end&m.digit&(m.Ltext==m.Rtext)).sum()==5
# Independent enumeration for 12 active task clusters
import itertools
t=l[l.end=='True'].assign(v=lambda g:g.delta.astype(int)).groupby('uid').v.sum()
x=t[t!=0].values
p=np.mean(np.abs(np.array(list(itertools.product([-1,1],repeat=len(x))))@x)>=abs(x.sum()))
assert abs(p-0.00048828125)<1e-12
assert np.isclose(p,get('edge_tests.csv').query("dataset=='pre' and sample=='end' and group=='all' and endpoint=='delta'").p.iloc[0])
print('Verified',len(inv),'archive entries,',len(a),'arithmetic cases,',len(s),'pairs and exact p',p)

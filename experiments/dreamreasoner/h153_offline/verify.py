from pathlib import Path
import pandas as pd,numpy as np,sys,json,gzip,os,hashlib
from html.parser import HTMLParser
os.chdir(Path(__file__).resolve().parent)
archive='--archive' in sys.argv
if archive:
 for s in Path('SHA256.txt').read_text(encoding='utf-8').splitlines():
  assert hashlib.sha256(Path(s[66:]).read_bytes()).hexdigest()==s[:64]
def load(k):return pd.read_csv(k,keep_default_na=False)
e=load('directions.csv.gz')
steps=load('steps.csv.gz')
assert e.state.nunique()==1944 and e.id.nunique()==3670 and len(e)==7340 and len(steps)==13578
assert (e.groupby('id').side.nunique()==2).all()
m=e[e.pick & e.conflict]
assert m.state.nunique()==1622 and len(m)==3244 and m.uid.nunique()==307
assert (e.new!=e.old).equals(e.changed==1)
idx=['id','side']
agg=steps.groupby(idx)
t=e.set_index(idx).sort_index()
assert agg.size().equals(t.wait)
assert agg['value'].last().equals(t.new)
assert agg['value'].first().equals(t.at1)
assert agg['count'].sum().equals(t.context_n)
assert (e.right_context==(e.other>e.pos)).all()
assert (m.changed==1).sum()==878
c=load('controls.csv')
w={(a['id'],a['arm']):a for a in map(json.loads,gzip.open('continuations.jsonl.gz'))}
assert len(c)==74 and len(w)==148 and c.uid.nunique()==26
for u in c.itertuples():
 v=w[u.id,u.arm]['ids'];b=w[u.id,u.forced]['ids']
 assert v[u.pos]==u.new and b[u.pos]==u.old and u.effect==u.natural_ok-u.forced_ok
 assert len(v)==u.n_len and len(b)==u.f_len
 assert u.changed or v==b
 assert sum(i!=u.pos and v[i:i+1]!=b[i:i+1] for i in range(32))==u.others
a=c[c.forced_ok==1]
assert (len(a),a.changed.sum(),a.natural_ok.sum())==(46,36,27)
assert a.groupby('right_context').size().tolist()==[23,23]
assert a.groupby('right_context').effect.sum().tolist()==[-4,-15]
l=load('losses.csv')
assert set(l['case'])==set(c[c.effect==-1]['case']) and len(l)==19 and l.uid.nunique()==15
assert (l.new==l.at1).sum()==12 and (l.kind=='Pure').sum()==18 and l.n_sha.nunique()==18
for u in l.itertuples():
 assert u.needle in u.excerpt and u.excerpt in w[u.id,u.arm]['text']
assert 5588-1692==3896 and '5588-1692=3996' in w[3307,'B']['text'] and '5588-1692 = 3896' in w[3307,'C']['text']
assert w[3299,'A']['ids'][160:]==w[3306,'A']['ids']
p=load('paired.csv')
assert p[p.both_correct].left_gain.value_counts().to_dict()=={1:14,0:4,-1:2}
v=m[(m.side=='a')&~m.uid.isin(c.uid)&m.strict&(m.delayed_minus_now!='')]
assert len(v)==228 and np.where(v.pos<v.other,-v.delayed_minus_now.astype(float),v.delayed_minus_now.astype(float)).sum()==-1
assert len(load('tests.csv').query("family=='direct'"))==7
result=dict(status='OK',directions=len(e),steps=len(steps),controls=len(c),verified_losses=len(l),continuations=len(w))
if archive:
 class Check(HTMLParser):
  def __init__(self):super().__init__();self.ids=[];self.tables=0
  def handle_starttag(self,k,attrs):
   if k=='details':self.ids.append(dict(attrs)['id'])
   if k=='table':self.tables+=1
 parser=Check()
 parser.feed(Path('H153.html').read_text(encoding='utf-8'))
 assert parser.tables==4 and len(parser.ids)==74 and set(parser.ids)==set('c'+c['case'])
 result['cards']=len(parser.ids)
else:Path('validation.json').write_text(json.dumps(result,indent=2))
print(result)

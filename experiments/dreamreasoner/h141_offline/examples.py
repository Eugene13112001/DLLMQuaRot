"""Human-readable fork audit. Relative block positions, not absolute offsets."""
from common import *
import orjson as js,hashlib,gzip
from tokenizers import Tokenizer
def file(num,key):
 r=D.parent/f'h{num}_offline';f=r/key
 assert hashlib.sha256(f.read_bytes()).hexdigest()==dict((s[66:],s[:64]) for s in (r/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines())[key]
 return f
tok=Tokenizer.from_file(str(file(100,'tokenizer.json')))
def decode(x):return tok.decode(x,skip_special_tokens=False)
m=pd.read_csv('merge_events.csv.gz')
f=pd.read_csv('forks.csv.gz').merge(m[['id','after_two','changed_sites','at_two_left','at_two_right','partial_merge']],on='id',validate='1:1').set_index('id')
rows=[]
for i,x,y in map(js.loads,gzip.open(file(137,'blocks.jsonl.gz'))):
 r=f.loc[i]
 if not (r.pick and r.ref=='B'):continue
 a,b=r.A,r.B
 def run(z):
  p=z[1];written={j:t for h,T,P,c,w,q in z for j,t in zip(c,w)}
  return dict(zip(p[0],p[1])),written
 l,X=run(x);h,Y=run(y)
 assert X[a]==r.a_initial and Y[b]==r.b_initial
 diff=sorted(j for j in X if X[j]!=Y[j])
 def word(v):return repr(decode([int(v)]))
 rows.append(dict(id=i,uid=r.uid,mode=r['mode'],kind=r.kind,bl=r.bl,step=r.step,exact=r.exact,extra=r.extra,A=a,B=b,same=r.same,
    initial_A=word(r.a_initial),initial_B=word(r.b_initial),next_B_if_A=word(l[b]),next_A_if_B=word(h[a]),final_B_if_A=word(X[b]),final_A_if_B=word(Y[a]),
    masks=r.masks,still_open=int(max(r.at_two_left,r.at_two_right)<r.masks),after_two=r.after_two,route=r.route,other_t1=r.shock_n,first=r['first'],final_changes=len(diff),
    diff=' | '.join(str(j)+' '+word(X[j])+' -> '+word(Y[j]) for j in diff),
    written_A=repr(decode([X[j] for j in sorted(X)])),written_B=repr(decode([Y[j] for j in sorted(Y)])),delta=r.delta))
d=pd.DataFrame(rows)
assert len(d)==1651
save(d,'examples.csv.gz')
g=d[(d.exact==1)&(d.extra==0)&(d.still_open==1)&(d.kind=='Pure')]
for mask in [(g.after_two=='agreed')&(g.other_t1>0),(g.route=='both')&(g['first']==2)&(g.same==1),(g.route=='third_only')]:
 print(g[mask].sort_values(['final_changes','id']).head(3)[['id','uid','mode','bl','step','A','B','initial_A','initial_B','next_B_if_A','next_A_if_B','other_t1','after_two','final_changes','diff']].to_string(index=False))

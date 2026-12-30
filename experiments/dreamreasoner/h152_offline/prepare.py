"""Rebuild direction of timing effects from both recorded schedules, independently of grades."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib, os, gzip, orjson, json
D=Path(__file__).resolve().parent
os.chdir(D)
hashes={}
def src(h,k):
 d=D.parent/f'h{h}_offline'
 sums={v[66:]:v[:64] for v in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
 f=d/k
 digest=hashlib.sha256(f.read_bytes()).hexdigest()
 assert digest==sums[k]
 hashes[f'H{h}/{k}']=digest
 return f
def save(x,f):
 pd.DataFrame(x).to_csv(f,index=False,float_format='%.14g',lineterminator='\n',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
def features(h,t,p,a,b):
 # Only data visible before either write. Candidate identity is supplied.
 x,y=p[h.index(a)],p[h.index(b)]
 near=[(j,k,u) for j,k,u in zip(h,t,p) if j not in (a,b)]
 d=abs(a-b)
 z=dict(pa=x,pb=y,gap=x-y,dist=np.log(d),adj=int(d==1),ab=np.sign(b-a),ab_adj=int(d==1)*np.sign(b-a),
        same=int(t[h.index(a)]==t[h.index(b)]),masks=len(h),p3=max([u for j,k,u in near]+[0]),std=np.std(p),mean=np.mean(p))
 for s,i in [('a',a),('b',b)]:
  z[s+'pos']=i
  z[s+'copies']=sum(k==t[h.index(i)] for j,k,u in near)
  for direction in [-1,1]:
   key=s+('L' if direction<0 else 'R')
   v=[(abs(i-j),u) for j,k,u in near if (j-i)*direction>0]
   r,u=min(v,default=(32,0))
   z[key+'one']=int(r==1)
   z[key+'near']=1/r
   z[key+'p']=u/r
 return z
def records(f):return map(orjson.loads,gzip.open(f))
def build():
 t=pd.read_csv(src(143,'branches.csv.gz'),low_memory=False).set_index('id')
 feats={};info={}
 for i,x,y in records(src(137,'blocks.jsonl.gz')):
  r=t.loc[i];a,b=int(r.A),int(r.B)
  h,tok,p=x[0][:3]
  assert x[0][:3]==y[0][:3] and x[0][3]==[a] and y[0][3]==[b]
  u,v=tok[h.index(a)],tok[h.index(b)]
  assert (u,v)==(r.a_initial,r.b_initial)
  def writes(w):
   out={j:k for _,_,_,c,vals,_ in w for j,k in zip(c,vals)}
   assert set(h)==set(out) and len(h)==sum(len(z[3]) for z in w)
   return out
  l,m=writes(x),writes(y)
  assert (l[a],m[b],m[a],l[b])==(u,v,r.a_written,r.b_written)
  assert (m[a]!=u,l[b]!=v)==(r.a_changed,r.b_changed)
  assert sum(l[j]!=m[j] for j in h if j not in [a,b])==r.third_n
  assert not r.a_forced and not r.b_forced
  f=features(h,tok,p,a,b)
  assert np.allclose([f['pa'],f['pb']],[r.pa,r.pb])
  if r.state in feats:assert feats[r.state]==f
  feats[r.state]=f
  info[i]=dict(native=x[0][5]==[a],highest=f['pa']==max(p),conflict=r.ref=='B' and x[0][5]==[a])
 assert len(info)==len(t)==3670
 z=t['uid mode kind ref source state idx bl step A B pick top_two exact extra review free strict no_follow goldA goldB delta a_initial b_initial a_written b_written a_changed b_changed bf_a bf_b firstA firstB a_wait b_wait third third_n local'.split()].join(pd.DataFrame(info).T)
 z['target']=z.b_changed-z.a_changed
 z['route']=np.select([z.target==1,z.target==-1,z.a_changed==1],['B_only','A_only','both'],'none')
 z['inconsistent']=z.groupby('state').target.transform('nunique')>1
 assert z.groupby('state').uid.nunique().max()==1
 save(z.reset_index(),'all.csv.gz')
 s=z[z.pick].sort_values('idx').reset_index()
 f=pd.DataFrame([feats[k] for k in s.state])
 assert len(f)==1944
 save(f,'features.csv.gz')
 prev=pd.read_csv(src(142,'features.csv.gz'))
 assert s.state.equals(prev.state)
 s['slot']=prev.slot
 split=pd.read_csv(src(142,'splits.csv.gz'))
 for seed,r in split.groupby('seed'):
  r=r.sort_values('idx').reset_index()
  assert s.uid.equals(r.uid)
  s[str(seed)]=r.fold
 save(s,'states.csv.gz')
 # Four-way interventions, including non-canonical duplicates. Natural vs forced within same order.
 a=pd.read_csv(src(137,'arms.csv'))
 c=pd.read_csv(src(137,'controls_annotated.csv'))
 g=z[z.source=='H94'].copy()
 for k,r in a.groupby('arm'):
  for field in ['score','reason','pred','token']:
   g[k+'_'+field]=r.set_index('id')[field]
 for side,r in c.groupby('side'):
  assert (r.grade_n-r.grade_f==r.effect).all()
  g['cost_'+side]=-r.set_index('id').effect
 assert (g.cost_a==g.C_score-g.B_score).all() and (g.cost_b==g.E_score-g.A_score).all()
 g['direction']=g.cost_b-g.cost_a
 g['fixed_delta']=g.C_score-g.E_score
 assert (g.delta==g.fixed_delta+g.direction).all() and len(g)==37
 save(g.reset_index(),'controls.csv')
 Path('input.json').write_text(json.dumps(hashes,indent=2))
 print(s.groupby(['conflict','mode','kind']).size())
 print(g.groupby(['cost_a','cost_b']).size())
if __name__=='__main__':build()

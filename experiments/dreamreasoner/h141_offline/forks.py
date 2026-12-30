"""Audit alternative orders, isolate other positions and masked-token effects."""
from common import *
import hashlib,gzip,orjson as js
root=Path('../h137_offline')
refs={v[66:]:v[:64] for v in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
def file(k):
 f=root/k;assert hashlib.sha256(f.read_bytes()).hexdigest()==refs[k]
 return f
def read(k):return pd.read_csv(file(k+'.csv'),low_memory=False)
d=read('timing').merge(read('teacher'),on='id',validate='1:1').set_index('id')
def seq(name):return map(js.loads,gzip.open(file(name+'.jsonl.gz')))
def written(steps):
 vals={}
 for h,t,p,c,w,q in steps:
  for i,v in zip(c,w):
   assert i not in vals
   vals[i]=v
 return vals
def after(z,x):
 h,t,p,c,w,q=z[1];i=h.index(x)
 return t[i],p[i],int(x in c)
def peers(z):
 h,t,p,c,w,q=z[1];return dict(zip(h,t))
def test(id,z,v,r):
 a,b=r.A,r.B
 h,t,p,c,w,q=z[0];assert z[0][:3]==v[0][:3] and c==[a] and v[0][3]==[b]
 ia=h.index(a);ib=h.index(b);ta=t[ia];tb=t[ib]
 assert (ta,tb)==(r.a_initial,r.b_initial)
 A=written(z);B=written(v)
 assert set(A)==set(B)==set(h)
 assert A[a]==ta and B[b]==tb and B[a]==r.a_written and A[b]==r.b_written
 ga,gb=peers(z),peers(v);rest=set(h)-{a,b}
 assert set(ga)&set(gb)==rest
 moved={j for j in rest if A[j]!=B[j]}
 now={j for j in rest if ga[j]!=gb[j]}
 a1,pa1,wa=after(v,a);b1,pb1,wb=after(z,b)
 first=(a1!=ta)+(b1!=tb)
 ch=int(B[a]!=ta)+int(A[b]!=tb)
 assert int(bool(moved or ch))==r.local
 # no further policy deviations until both orders have completed the block
 def extra(branch):
  return sum(set(c)!=set(q) or any(t[h.index(j)]!=k for j,k in zip(c,w)) for h,t,p,c,w,q in branch[1:])
 def partner(branch,pos):
  return sum(t[h.index(j)]!=k for j,k in zip(branch[1][0],branch[1][1]) if j in rest)
 x=extra(z)+extra(v)
 # include measured masks only; no support for a third site with just two masks
 side='both' if ta!=r.bf_a and tb!=r.bf_b else 'A_only' if ta!=r.bf_a else 'B_only' if tb!=r.bf_b else 'neither'
 if r.kind=='unknown':side='unknown'
 else:assert (side=='neither')==(r.kind=='Pure')
 return dict(id=id,masks=len(h),adj=int(abs(a-b)==1),distance=abs(a-b),same=int(ta==tb),pa=p[ia],pb=p[ib],gap=p[ia]-p[ib],
  rank=1+sum(y>p[ib] for y in p),type=side,firstA=int(a1!=ta),firstB=int(b1!=tb),first=first,pa1=pa1,pb1=pb1,writeA=wa,writeB=wb,
  pair_change=ch,pair=int(ch>0),third=int(bool(moved)),third_n=len(moved),shock=int(bool(now)),shock_n=len(now),n_rest=len(rest),
  overlap=len(moved&now),other_A=partner(z,a),other_B=partner(v,b),recovered=int(first>0 and not ch),
  new_pair=int(first==0 and ch>0),immediate_same=int(first==0 and not now),
  route='both' if moved and ch else 'pair_only' if ch else 'third_only' if moved else 'same_block',extra=x)
rows=[];comp={}
for i,z,v in seq('blocks'):
 r=d.loc[i];rows.append(test(i,z,v,r))
 if r.source=='H94':comp[i]=(z,v)
t=d.reset_index().merge(pd.DataFrame(rows),on='id',validate='1:1')
assert len(t)==3670
# Always prefer exact histories. One comparison per shared state, without looking at outcomes.
t['pick']=t.id.isin(t.sort_values(['exact','primary','id'],ascending=[False,False,True]).drop_duplicates('state').id)
assert t['pick'].sum()==1944
assert (t.firstA==t.a_first.eq(1)).all() and (t.firstB==t.b_first.eq(1)).all()
save(t,'forks.csv.gz')
# Fixed-value comparison of order with common original values in both sites.
ctl={(a['id'],a['arm']):a['steps'] for a in seq('control')}
ctrl=read('controls_annotated');out=[]
for i,(l,r) in comp.items():
 a,b=d.loc[i,['A','B']]
 assert l==ctl[i,'A'] and r==ctl[i,'B']
 vals={k:written(ctl[i,k]) for k in 'ABCE'}
 assert vals['C'][a]==vals['E'][a]==vals['A'][a] and vals['E'][b]==vals['C'][b]==vals['B'][b]
 def diff(x,y):return len([j for j in vals[x] if j not in (a,b) and vals[x][j]!=vals[y][j]])
 p=ctrl[ctrl.id==i]
 scores=dict(zip(p.natural,p.grade_n))|dict(zip(p.forced,p.grade_f))
 out.append(dict(id=i,uid=d.at[i,'uid'],mode=d.at[i,'mode'],kind=d.at[i,'kind'],ref=d.at[i,'ref'],AB=diff('A','B'),EC=diff('E','C'),
  AE=diff('A','E'),BC=diff('B','C'),**{'correct_'+k:v for k,v in scores.items()}))
save(out,'forced.csv')
print(t.groupby(['pick','ref','kind']).size())
print(pd.DataFrame(out).groupby(['mode','kind'])[['AB','EC','AE','BC']].agg(lambda x:(x>0).sum()))

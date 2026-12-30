"""Retrospective fixed-site transitions. Never use future-selected sites for prediction."""
from local import *
import hashlib,gzip,orjson
files={'H64':'e27088be9cebce38cf9c7b4552a1ba139191da661e1f7b6152308d1b3d0836b7',
       'H82':'4de7e0f9a22a2286f3d1f98b46a2c4dc267a0880ff46e16f18af8fb81f489e1d'}
rows=[]
def metric(a,x,y):
 i=a['pos'].index(x);j=a['pos'].index(y)
 p=a['probs'];b=a['teacher'];t=a['tok'];v=a['teacher_tok']
 return np.array([p[i]-p[j],b[i]-b[j],t[i],t[j],v[i],v[j]])
for src,sha in files.items():
 path=Path('../h96_offline')/(src+'.jsonl.gz')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
 prev={}
 for line in gzip.open(path):
  a=orjson.loads(line)
  key=(a['key'],a['block']);old=prev.get(key)
  prev[key]=a
  if old is None or not a['gate']:continue
  assert a['n']>old['n']
  f=a['winner'];x=a['pos'][0];y=a['pos'][f if f else 1]
  assert x!=y and x in old['pos'] and y in old['pos']
  q0,b0,u0,v0,r0,s0=metric(old,x,y)
  q1,b1,u1,v1,r1,s1=metric(a,x,y)
  kind=('Pure' if u1==r1 and v1==s1 else 'Mixed') if f else ('clean' if u1==r1 else 'token_only')
  assert q1>=0 and (b1<=0 if f else b1>=0)
  rows.append(dict(uid=a['uid'],key=a['key'],mode=a['mode'],src=src,block=a['block'],n=a['n'],prev=old['n'],lag=a['n']-old['n'],
    previous_gate=old['gate'],previous_agreement=old['winner']==0 and old['tok'][0]==old['teacher_tok'][0],
    x=x,y=y,kind=kind,tie=q1==0 or b1==0,previous_tie=q0==0 or b0==0,
    q0=q0,q1=q1,b0=b0,b1=b1,prev_conflict=q0*b0<0,prev_same_conflict=q0>0 and b0<0,prior_same_order=q0*b0>0,
    q_cross=q0<0 and q1>0,bf_cross=b0>0 and b1<0,
    prev_token_diff=u0!=r0 or v0!=s0,now_token_diff=u1!=r1 or v1!=s1,
    all_stable=(u0==u1==r0==r1 and v0==v1==s0==s1),K4_changed=(u0!=u1 or v0!=v1),BF_changed=(r0!=r1 or s0!=s1),
    delta_abs=abs(q1-b1)-abs(q0-b0),error0=abs(q0-b0),error1=abs(q1-b1)))
t=pd.DataFrame(rows)
assert not t.duplicated(['key','n']).any()
ev=load()[['key','n','kind','H82swap','prefix','edit','result']]
a=t.merge(ev.drop(columns='kind'),validate='1:1',on=['key','n'])
assert len(a)==len(t)
p=ev.rename(columns={'n':'prev','H82swap':'old_edit'})[['key','prev','old_edit']]
a=a.merge(p,on=['key','prev'],validate='1:1')
assert len(a)==len(t)
a['tie_free']=~a.tie&~a.previous_tie
a['new_order_without_new_values']=a.prior_same_order&a.all_stable
a['new_mixed']=~a.prev_token_diff&a.now_token_diff
a['q_only']=a.K4_changed&~a.BF_changed
a['bf_only']=a.BF_changed&~a.K4_changed
save(a,'sites.csv.gz')
fields=['prev_conflict','prev_same_conflict','prior_same_order','q_cross','bf_cross','prev_token_diff','now_token_diff','all_stable','K4_changed','BF_changed',
        'delta_abs','error0','error1','new_order_without_new_values','new_mixed','q_only','bf_only']
rows=[]
for scope,u in [('any',a),('one_step',a[a.lag==1]),('one_step_no_edit',a[(a.lag==1)&(a.old_edit==0)]),('one_step_no_edit_untied',a[(a.lag==1)&(a.old_edit==0)&a.tie_free]),
  ('one_step_after_clean',a[(a.lag==1)&a.previous_agreement&(a.old_edit==0)]),('earlier_check_untied',a[a.tie_free&(a.old_edit==0)])]:
 for (src,m,kind),d in u.groupby(['src','mode','kind']):
  avg=d.groupby('uid')[fields].mean()
  rows.append(dict(scope=scope,src=src,mode=m,kind=kind,tasks=len(avg),n=len(d),stable_n=int(d.all_stable.sum()),new_order_stable_n=int(d.new_order_without_new_values.sum()),
      new_mixed_n=int(d.new_mixed.sum()),aligned_n=int(d.prior_same_order.sum()),q_cross_n=int((d.prior_same_order&d.q_cross).sum()),bf_cross_n=int((d.prior_same_order&d.bf_cross).sum()),**avg.mean().to_dict()))
r=pd.DataFrame(rows)
save(r,'sites_summary.csv')
print(r.query("src=='H82' and scope=='one_step_no_edit_untied'")[['mode','kind','tasks','n','stable_n','new_order_stable_n','new_mixed_n','aligned_n','q_cross_n','bf_cross_n','prev_conflict','all_stable']].round(4).to_string(index=False))

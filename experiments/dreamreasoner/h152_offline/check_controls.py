from prepare import *
t=pd.read_csv('four_way.csv').set_index('id')
z={(r['id'],r['arm']):r['steps'] for r in records(src(137,'control.jsonl.gz'))}
assert len(z)==148
events=[]
for i,r in t.iterrows():
 for left,right,pos,wait in [('A','E',r.B,r.b_wait),('B','C',r.A,r.a_wait)]:
  l,b=z[i,left],z[i,right]
  assert l[:wait]==b[:wait]
  assert l[wait][:4]==b[wait][:4]
  h,v,p,c,w,_=l[wait]
  assert pos in c and v[h.index(pos)]==w[c.index(pos)]
  diff=[j for j,k,a in zip(c,w,b[wait][4]) if k!=a]
  assert set(diff)<={pos} and b[wait][4][c.index(pos)]==l[0][1][l[0][0].index(pos)]
  assert len(diff)==int(r.b_changed if left=='A' else r.a_changed)
  events.append(dict(id=i,uid=r.uid,natural=left,forced=right,position=pos,wait=wait,changes=len(diff),strict_conflict=r.strict and r.conflict,
    old=b[wait][4][c.index(pos)],new=w[c.index(pos)],effect=r[left+'_score']-r[right+'_score']))
save(events,'control_check.csv')
a=pd.read_csv(src(151,'at_commit.csv'))
j=a.merge(pd.read_csv('all.csv.gz'),left_on=['uid','q','block'],right_on=['uid','mode','bl'],how='left',suffixes=['_commit','_fork'])
j['same_step']=j.step_commit==j.step_fork
j['same_pos']=(j.abs_pos-j.block==j.A)|(j.abs_pos-j.block==j.B)
save(j[['tag','uid','q','block','abs_pos','step_commit','step_fork','A','B','same_step','same_pos','id']],'anchors.csv')
assert not j.same_step.any() and not j.same_pos.any()
Path('more_inputs.json').write_text(json.dumps(hashes,indent=2))
print('Checked',len(events),'contrasts and',len(a),'anchors')

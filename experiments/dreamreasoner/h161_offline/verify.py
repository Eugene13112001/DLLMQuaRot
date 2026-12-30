from core import *
import sys,hashlib,bisect
if '--archive' in sys.argv:
 for l in Path('SHA256.txt').read_text(encoding='utf-8-sig').splitlines():
  assert hashlib.sha256(Path(l[66:]).read_bytes()).hexdigest()==l[:64],l
 html=Path('H161.html').read_text(encoding='utf-8')
 assert html.count('<details ')==414 and html.count('</details>')==414
 assert js.loads(html.split('id="texts">')[1].split('</script>')[0])==t
else:
 for f in ('sources.json','schedule_sources.json'):
  for p,s in js.loads(Path(f).read_bytes()).items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==s
w=pd.read_csv('contrasts.csv.gz')
a=pd.read_csv('anchors.csv').set_index('num')
E=load('token_ends.jsonl.gz')
R=load('schedule.jsonl.gz')
assert len(u)==3744 and u.key.is_unique and len(R)==1272 and len(T)==2574
assert set(u[u.include!='loop'][['A_sha','B_sha']].values.ravel())==set(R)
assert len(w)==414 and set(w.key)==set(u.query("include=='rated' and delta!=0").key)
assert len(a)==104 and set(a.index)==set(w.wrong)==set(notes) and set(w.correct)==set(v.query('ok==1').num)
assert len(selected)==len(t)==len(E)==219
for i,b in selected.items():
 assert hashlib.sha256(js.dumps(b)).hexdigest()==v.digest[i]
 assert E[i][-1]==len(t[i].encode()) and len(b)==len(E[i])
for i,r in a.iterrows():
 for p,q,frag,end in [(r.char,r.stop,early.get(i,r.needle),r.pos),(r.second_char,r.second_stop,r.needle,r.second)]:
  assert compact(t[i][p:q])==compact(frag) and bisect.bisect_right(E[i],len(t[i][:q-1].encode()))==end
M=pd.read_csv('schedule_compare.csv').set_index('key')
b=u.set_index('key')
for r in w.itertuples():
 y=b.loc[r.key]
 assert not (y.A_loop or y.B_loop or y.A_cap or y.B_cap or y.review) and y.both_end
 x,z=selected[r.wrong],selected[r.correct];f=r.first_diff
 assert x[:f]==z[:f] and x[f:f+1]!=z[f:f+1] and r.err==a.at[r.wrong,'pos']
 k=M.loc[r.key]
 assert len(R[k.accepted])==len(z) and len(R[k.rejected])==len(x)
 assert max(R[k.rejected][r.err_start:r.err+1])==k.end_step
 assert r.lag_from_diff==(r.err-r.block)//32-(f-r.block)//32
 assert r.right_won==y.gradeB
p=u.query('primary')
q=w.query('primary')
assert (len(p),p.uid.nunique(),int(p.gradeA.sum()),int(p.gradeB.sum()))==(1068,193,712,713)
assert (len(q),q.uid.nunique(),len(q.drop_duplicates(['wrong','correct'])),q.within.sum(),q.no_follow.sum())==(157,50,77,59,2)
assert (q.status=='specific').sum()==129 and (q.relative=='prefix').sum()==6
assert len(pd.read_csv('counterparts.csv'))==len(w.drop_duplicates(['wrong','correct']))==153
for r in pd.read_csv('summary.csv').query("scope=='primary'").itertuples():
 a1=p[(p['mode'].eq(r.mode)|(r.mode=='all'))&(p.kind.eq(r.kind)|(r.kind=='all'))]
 assert (len(a1),sum(a1.delta>0),sum(a1.delta<0))==(r.n,r.gain,r.loss)
 s=a1.groupby('uid').delta.sum().astype(int)
 pm=np.array([1.])
 for delta in abs(s[s!=0]):
  pm=.5*(np.pad(pm,(0,2*delta))+np.pad(pm,(2*delta,0)))
 assert abs(pm[abs(np.arange(len(pm))-len(pm)//2)>=abs(sum(s))].sum()-r.p_task)<1e-10
eq=pd.read_csv('math_steps.csv')
m=eq.query("num==81 and expr=='5588-1692' and phase=='draft'").iloc[0]
assert (int(m.result_steps.split(',')[1]),m.last_operand,m.stated,m.true)==(3661,3663,3996,3896)
assert len(pd.read_csv('screen_unique.csv'))==715
assert abs(pd.read_csv('screen_tasks.csv').iloc[1].task_sign_p-0.0703125)<1e-12
print('H161 OK: 3744 records, 1272 schedules, 414 contrasts, 219 texts, 104 annotations, 9 exact tests')

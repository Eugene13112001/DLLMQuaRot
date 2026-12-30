from core import *
steps=load('schedule.jsonl.gz')
cat=pd.read_csv('../h160_offline/catalog.csv')
digs=cat.set_index('sha').digest
q=pd.read_csv('equations.csv.gz')
w=pd.read_csv('contrasts.csv.gz')
a=pd.read_csv('anchors.csv').set_index('num')
m=u.set_index('key')
tokens=[]
for i in list(selected):tokens.append([i,ends(i).tolist()])
with gzip.open('token_ends.jsonl.gz','wb') as fp:
 for r in tokens:fp.write(js.dumps(r)+b'\n')
rows=[];eqs=[]
for r in w.itertuples():
 y=m.loc[r.key]
 neg,ok=(y.A_sha,y.B_sha) if y.gradeB else (y.B_sha,y.A_sha)
 s=steps[neg];os1=steps[ok]
 i,j=r.wrong,r.correct
 e=a.loc[i]
 assert digs[neg]==v.digest[i] and digs[ok]==v.digest[j]
 lo=r.err_start;hi=r.err
 b=max(0,r.block)
 rows.append(dict(key=r.key,rejected=neg,accepted=ok,first_diff_step_wrong=s[r.first_diff] if r.first_diff<len(s) else None,
 first_diff_step_right=os1[r.first_diff] if r.first_diff<len(os1) else None,
 start_step=min(s[lo:hi+1]),end_step=max(s[lo:hi+1]),step_end_id=s[hi],steps_after_block=max(s[lo:hi+1])-max(s[b:r.block+32]),
 bstart=r.block,lag=r.lag_from_choice))
 for k,h in [(i,neg),(j,ok)]:
  for z in q[q.digest==digs[h]].itertuples():
   start=where(k,z.start);p=where(k,z.rhs);end=where(k,z.at)
   assert selected[k][p:end+1]==[15+int(x) for x in str(z.stated)]
   past=steps[h]
   lt=max(past[o] for o in range(start,p) if 15<=selected[k][o]<=24)
   rt=min(past[p:end+1])
   eqs.append((h,k,z.expr,z.stated,z.true,z.wrong,z.phase,start,p,end,lt,rt,','.join(map(str,past[p:end+1]))))
save(rows,'schedule_compare.csv')
eq=pd.DataFrame(eqs,columns='sha num expr stated true wrong phase start rhs end last_operand first_result result_steps'.split()).drop_duplicates()
save(eq,'math_steps.csv')
print(eq[eq.expr.isin(['5588-1692','41-80+89'])].drop(columns='sha').drop_duplicates().to_string(index=False))
print(w.merge(pd.DataFrame(rows),on='key').query('key in ["3307","3279","2370","1083","4583","1406","1205","97","1425"]')[['key','wrong','correct','block','first_diff','err','lag_from_diff','kind','phase','steps_after_block']].to_string(index=False))
print('same incident',w.query('primary').groupby(['mode','kind']).wrong.nunique())
print('revisit',[(i,where(i,matches(i,k)[0][0])) for i,k in [(197,'no solution in (0, π/2)'),(197,'200th solution corresponds to k=200')]])

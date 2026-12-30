from core import *
assert set(notes)==set(v.query('ok==0').num)
ar=pd.read_csv('equations.csv.gz')
def decision(i):
 cat,needle,msg=notes[i]
 m=matches(i,needle)
 assert m,i
 final=t[i].find('</think>')
 fin=[j for j in m if j[0]>final]
 p,q=(fin or m)[0]
 if i in early:
  x,y=matches(i,early[i])[0]
  assert x<final,(i,x,final)
 else:x,y=p,q
 status='unresolved' if cat=='uncertain' else 'guess' if cat=='guess' else cat if cat in ('grading','output') else 'specific'
 return dict(num=i,uid=v.uid[i],mode=v['mode'][i],status=status,category=cat,needle=needle,earlier=early.get(i,''),assessment=msg,
  phase='draft' if x<final else 'answer',start=where(i,x),pos=where(i,y-1),char=x,stop=y,example=snippet(i,x,146),second=where(i,q-1),second_char=p,second_stop=q,
  second_context=snippet(i,p,140),has_final=int(p>final),answer=t[i][-274:],draft_end=where(i,final) if final>=0 else None)
marks={i:decision(i) for i in notes}
save(marks.values(),'anchors.csv')
rows=[]
for r in u.query("include=='rated' and delta!=0").itertuples():
 i,j=map(int,(r.Anum,r.Bnum) if r.gradeB else (r.Bnum,r.Anum))
 f=marks[i]
 assert v.ok[j]==1 and v.ok[i]==0
 a,b=selected[i],selected[j]
 assert a[:r.different]==b[:r.different] and a!=b and r.different>=max(0,r.bl)
 h=matches(j,early.get(i,notes[i][1]));z=matches(j,notes[i][1])
 err=f['pos']
 phase='prefix' if err<r.different else 'overlap' if f['start']<r.different else 'later'
 lag=(err-r.bl)//32-(r.different-r.bl)//32
 rows.append(dict(key=r.key,family=r.family,uid=r.uid,mode=r.mode,kind=r.kind,primary=r.primary,conflict=r.conflict,pick=r.pick,strict=r.strict,no_follow=r.no_follow,
  wrong=i,correct=j,status=f['status'],category=f['category'],right_won=int(r.gradeB),block=r.bl,step=r.step,first_diff=r.different,within=r.in_block,
  err=err,err_start=f['start'],phase=f['phase'],relative=phase,after_diff=err-r.different,err_block=r.bl+32*((err-r.bl)//32),lag_from_choice=(err-r.bl)//32,lag_from_diff=lag,
  same_cue=int(bool(h)),same_final_cue=int(bool(z)),other_cue=snippet(j,h[0][0],82) if h else '',
  right_end=t[j][-365:]))
w=pd.DataFrame(rows)
save(w,'contrasts.csv.gz')
print(w.groupby(['primary','status','relative']).size())
assert len(w)==414
A=pd.DataFrame(marks.values())
print(A.groupby(['status','phase']).size())
p=w[w.primary]
print(p.groupby(['kind','mode','status']).size())
print('prefix',w[w.relative!='later'][['wrong','correct','key','err','first_diff']].head(12))
print('samecue',p[p.same_cue>0][['wrong','correct','key','same_final_cue']].drop_duplicates(['wrong','correct']))
def stats(frame,scope):
 for q in ['all','K','Q']:
  for k in ['all','Pure','Mixed']:
   a=frame[(frame['mode'].eq(q)|(q=='all'))&(frame.kind.eq(k)|(k=='all'))]
   if not len(a):continue
   b=a[a.delta!=0]
   groups=a.groupby('uid').delta.sum().astype(int)
   dist={0:1}
   for val in groups[groups!=0]:
    nxt={}
    for s,n in dist.items():
     for j in (s+val,s-val):nxt[j]=nxt.get(j,0)+n
    dist=nxt
   p=sum(n for s,n in dist.items() if abs(s)>=abs(groups.sum()))/sum(dist.values())
   yield dict(scope=scope,mode=q,kind=k,n=len(a),tasks=a.uid.nunique(),unique_text_pairs=len(a.drop_duplicates(['Adig','Bdig'])),A=int(a.gradeA.sum()),B=int(a.gradeB.sum()),gain=int((a.delta>0).sum()),loss=int((a.delta<0).sum()),both_ok=sum(a.outcome=='both_ok'),both_bad=sum(a.outcome=='both_bad'),p_task=p,flip_in_block=int(b.in_block.sum()),flip_later=int((~b.in_block).sum()),flip_no_follow=int(b.no_follow.sum()))
d=u[u.primary]
r=w.query("status=='specific' and relative=='later'")
l=[]
for scope,frame in [('primary',d),('strict',d[d.strict]),('all_order',u.query('family=="order" and include=="rated"')),('forced',u.query('family=="forced" and include=="rated"')),('other_order',u.query('family=="order" and pick and not conflict and include=="rated"')),('exclude_format',d[~d.key.isin(p[p.status=='grading'].key)]),('text_pair',d.drop_duplicates(['Adig','Bdig'])),('in_block',d[d.in_block]),('later_or_same',d[~d.in_block])]:
 l.extend(stats(frame,scope))
save(l,'summary.csv')
l=[]
for scope,frame in [('primary',r[r.primary]),('distinct_text',r[r.primary].sort_values('first_diff').drop_duplicates(['wrong','correct'])),('draft',r[r.primary & (r.phase=='draft')]),('order',r[r.family=='order']),('forced',r[r.family=='forced'])]:
 for (q,k),g in [(('all','all'),frame)]+list(frame.groupby(['mode','kind'])):
  x=g.lag_from_diff
  l.append(dict(scope=scope,mode=q,kind=k,n=len(x),tasks=g.uid.nunique(),draft=sum(g.phase=='draft'),same_block=sum(x==0),next8=sum(x.between(1,8)),later=sum(x>8),median_blocks=x.median(),median_tokens=g.after_diff.median()))
save(l,'timing.csv')
print(pd.DataFrame(l).head(11).to_string(index=False))
print(pd.DataFrame(marks.values()).category.value_counts())

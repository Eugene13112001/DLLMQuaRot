from extract import *
z=get(src(152,'states.csv.gz')).merge(get(src(137,'timing.csv'))[['id','left','right','ln','rn']],on='id',validate='1:1')
grp=dict(tuple((k,v) for k,v in z.groupby('right')))
pre={}
for k,u,q,s,blocks,checks in lines('edits.jsonl.gz'):
 if k not in grp:continue
 by={b:(v,t) for b,v,t in blocks}
 for r in grp[k].itertuples():
  ids,times=by[r.bl]
  pre[r.id]=ids,times
assert len(pre)==len(z)
out=[]
tab=z.set_index('id')
for i,x,y in lines(src(137,'blocks.jsonl.gz')):
 if i not in pre:continue
 r=tab.loc[i]
 h,t,p=x[0][:3]
 assert h==y[0][0] and t==y[0][1]
 ids,times=pre[i];n=int(r.rn)
 assert all(times[j]>=n for j in h) and all(times[j]<n for j in range(32) if j not in h),(i,n,times,h)
 L,R=sorted([r.A,r.B]);lt,rt=t[h.index(L)],t[h.index(R)]
 vis=layout(ids,times,n,L,R)
 row=dict(id=i,L=L,R=R,lt=lt,rt=rt,left_token=dec(lt),right_token=dec(rt),pl=p[h.index(L)],pr=p[h.index(R)],masks=len(h),visible=vis,**flags(vis,dec(rt)))
 for arm in [x,y]:
  v=ids.copy()
  assert arm[0][3] in [[L],[R]]
  label='L' if arm[0][3]==[L] else 'R'
  for hh,tt,pp,c,w,_ in arm:
   for j,val in zip(c,w):v[j]=val
  row[label+'text']=tk.decode([i for i in v if i>=0],skip_special_tokens=False)
  other=R if label=='L' else L
  row[label+'delayed']=dec(v[other])
  row[label+'changed']=int(v[other]!=t[h.index(other)])
  row[label+'spill']=sum(tt0!=arm[1][1][arm[1][0].index(j)] for j,tt0 in zip(h,t) if j not in (L,R))
  row[label+'eqs']=str([(m.group(),corr) for m,x0,op,y0,val,corr in eqs(string(v))])
 out.append(row)
a=z.merge(pd.DataFrame(out),on='id',validate='1:1')
a['left_gain']=np.where(a.A==a.L,-a.delta,a.delta)
a['end']=a.R>=24
a['preserve']=a.Rchanged-a.Lchanged
a['distance']=a.R-a.L
a['direction']=np.sign(a.Lspill-a.Rspill)
for v in ['Lchanged','Rchanged']:
 assert (a[v]==np.where((a.A==a.L)==(v=='Rchanged'),a.a_changed,a.b_changed)).all()
b=get(src(154,'pairs.csv.gz')).merge(a,on='id',suffixes=['_154',''])
for f in ['Ltext','Rtext','visible']:
 print('agreement',f,sum(b[f]==b[f+'_154']),len(b))
 assert (b[f]==b[f+'_154']).all()
save(a,'pairs.csv.gz')
Path('pair_inputs.json').write_text(json.dumps(refs,indent=2))
print(a[a.conflict].groupby(['mode','kind'])[['cue','eq','logic','digit','end','bridge']].sum())

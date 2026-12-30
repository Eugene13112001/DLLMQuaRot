from core import *
q=pd.read_csv('equations.csv.gz')
# Review of distinct mismatches, keyed by deterministic sorted equality table in frozen H160.
m=q[q.wrong==1].groupby(['expr','stated','true']).size().reset_index(name='n')
assert len(m)==80
keep=[3,5,8,11,13,14,15,16,17,18,19,20,22,23,24,25,31,34,35,36,37,39,42,44,45,46,47,49,52,53,56,57,58,62,64,66,67,68,69,70,71,72,74,76,79]
m['explicit']=m.index.isin(keep)
save(m,'equation_decisions.csv')
z=q.merge(m,on=['expr','stated','true'],how='left')
k=z[z.explicit==True]
assert not k.context.str.contains(r',\?').any()
one=k.sort_values('start').drop_duplicates('digest').set_index('digest')
g=q.groupby('digest').size()
s=[];rows=[]
for r in u.query('A_loop==0 and B_loop==0').itertuples():
 for side in 'AB':
  h=getattr(r,side+'dig')
  found=h in one.index
  f=one.loc[h] if found else None
  rows.append(dict(key=r.key,side=side,family=r.family,uid=r.uid,mode=r.mode,kind=r.kind,primary=r.primary,grade=getattr(r,'grade'+side),digest=h,all_equalities=g.get(h,0),flag=int(found),char=f.start if found else None,example=f.context if found else '',expected=f.true if found else None))
save(rows,'screen.csv.gz')
w=pd.read_csv('contrasts.csv.gz')
for name,df in [('primary',u[u.primary]),('distinct',u[u.primary].drop_duplicates(['Adig','Bdig'])),('forced',u.query('family=="forced" and include=="rated"'))]:
 for kind in ['all','Pure','Mixed']:
  for mode in ['all','K','Q']:
   sel=df[(df.kind.eq(kind)|(kind=='all'))&(df['mode'].eq(mode)|(mode=='all'))]
   for out,h in sel.groupby('outcome'):
    ca=h.Adig.isin(one.index);cb=h.Bdig.isin(one.index)
    s.append(dict(scope=name,kind=kind,mode=mode,outcome=out,n=len(h),tasks=h.uid.nunique(),same_text=sum(h.different==-1),same_block=sum(~h.in_block),a_flag=sum(ca),b_flag=sum(cb),both_flag=sum(ca&cb),neither_flag=sum(~ca&~cb)))
save(s,'screen_summary.csv')
print(pd.DataFrame(s).query("mode=='all' and kind=='all' and scope=='primary'").to_string(index=False))
print('flags',len(k),len(one),'digits',len(g))
print(k.merge(v,on='digest')[['num','expr','stated','true','ok']].drop_duplicates().to_string(index=False))
for k0 in [v.iloc[130],v.iloc[125]]:
 print('check',k0.uid)
print(w.query('primary').groupby(['kind','status']).size())

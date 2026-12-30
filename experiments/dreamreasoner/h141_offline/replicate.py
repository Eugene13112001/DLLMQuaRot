"""Replication on actual edits; same-token ID and within-stage controls; H17 step outcomes."""
from common import *
import hashlib
rng=np.random.default_rng(14103)
def source(h,k):
 d=D.parent/f'h{h}_offline'
 man={s[66:]:s[:64] for s in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
 assert hashlib.sha256((d/k).read_bytes()).hexdigest()==man[k]
 return pd.read_csv(d/k,low_memory=False)
a=pd.read_csv('native.csv.gz')
b=pd.read_csv('edits.csv.gz',low_memory=False)
assert not b.duplicated(['key','n']).any()
e=b[b.status=='ok'].copy()
e['explicit']=e.forced.eq(1)|e.forced_now.eq(1)
e['delay_bad']=e.old!=e.teacherA
e['open_bad']=e.other!=e.teacherB
e['type']=np.select([e.delay_bad&e.open_bad,e.delay_bad,e.open_bad],['both','delayed','opened'],'neither')
e.loc[e.restore.ne(1),'type']='unknown'
e['prior']=e.oldA
e['delayed_id']=e.old
e['opened_id']=e.other
e['delayed_p']=e.pa
e['adj']=e.adjacent
e['late']=e['first'].gt(1)&e.changed.eq(1)
e['return_old']=e.ever-e.changed
e['retained']=e.immediate*e.changed
e['postfall']=e.p1<e.pa
e['peer']=e.peers.gt(0)
e['shock']=e.peer & e.immediate.eq(0)
save(b.groupby(['src','mode','gate','status','kind']).size().reset_index(name='rows'),'intervention_coverage.csv')
def desc(d,by,k):
 g=d.groupby(by)
 save(g[[k0 for k0 in ['immediate','changed','ever','late','return_old','retained','wait','same','adj','peer','postfall'] if k0 not in by]].mean().join(g.size().rename('rows')).join(g.uid.nunique().rename('tasks')).reset_index(),k+'.csv')
desc(e,['src','mode','kind','explicit'],'intervention_rates')
u=e[e.restore.eq(1)&e.gate.eq(1)&~e.explicit].copy()
desc(u,['src','mode','kind','type'],'intervention_types')
a=a[(a.label>=2)&a.src.ne('alternate')].copy()
a['kind']=np.where(a.label.eq(2),'Pure','Mixed')
a['delay_bad']=a.b_tok!=a.b_teacher;a['open_bad']=a.a0!=a.abf
a['type']=np.select([a.delay_bad&a.open_bad,a.delay_bad,a.open_bad],['both','delayed','opened'],'neither')
a['same']=(a.a0==a.b_tok).astype(int);a['adj']=((a.A-a.b_pos).abs()==1).astype(int)
a['delayed_id']=a.b_tok;a['opened_id']=a.a0;a['delayed_p']=a.b_p
a['prior']=a.b_prior;a['rank']=a.b_rank;a['changed']=a.b_changed;a['immediate']=a.b_immediate
a['ever']=a.b_ever;a['wait']=a.b_wait;a['return_old']=a.b_ever-a.b_changed;a['retained']=a.b_changed*a.b_immediate
a['late']=(a.b_first>1)&a.b_changed.eq(1)
a['postfall']=a.b_p1<a.b_p
a['peer']=np.nan
c=pd.concat([a,u[u.src.isin(['H82','H35','Rank'])]],ignore_index=True)
assert (c.kind.eq('Pure')==c.type.eq('neither')).all()
c['depth']=pd.cut(c.block,[0,1024,4096,8192,16384,np.inf],right=False,labels=False)
c['confidence']=pd.cut(c.delayed_p,[-1,.2,.3,.4,.5,.56,1],labels=False)
c['hidden']=pd.cut(c.masks,[0,4,8,16,24,32],labels=False)
c['gapbin']=pd.cut(c.gap,[-1,0,.005,.01,.015,1],labels=False)
c['fresh']=c.prior.eq(1).astype(int)
c['same_prior']=c.prior.ge(0)
c['new']=c.immediate.eq(0)
desc(c,['src','mode','kind','same'],'same_id_rates')
desc(c,['src','mode','kind','immediate'],'first_step_rates')
cols='key n uid mode src kind type block state step delayed_id opened_id changed immediate same adj rank prior postfall'.split()
save(c[cols],'exposures.csv.gz')
tests=[];units=[]
def add(code,g,flag,st,fam,metric='changed'):
 t=g.assign(group=np.asarray(flag,int)).groupby(['uid',*st,'group'])[metric].mean().unstack().reindex(columns=[0,1]).dropna()
 if not len(t):return
 if st:t=t.groupby(level=0).mean()
 t.columns=['low','high'];t['diff']=t.high-t.low
 units.append(t.reset_index().assign(src=src,mode=m,contrast=code))
 tests.append(dict(family=src+'_'+fam,src=src,mode=m,contrast=code,low=t.low.mean(),high=t.high.mean(),**mean_test(t['diff'],rng)))
for (src,m),g in c.groupby(['src','mode']):
 p=g[g.kind=='Pure'];v=g[g.same_prior & (g['rank']==2)]
 add('Mixed',g,g.kind=='Mixed',[],'main')
 add('Pure_same_id',p,p.same,[],'main')
 for name,st in [('coarse',['adj','confidence','hidden','fresh']),('token',['delayed_id']),('token_adj',['delayed_id','adj']),('full',['delayed_id','adj','confidence','hidden','fresh'])]:
  x=v[v.kind=='Pure']
  add('same_'+name,x,x.same,st,'same')
 for name in ['opened','delayed','both']:
  x=g[g.type.isin(['neither',name])]
  add(name,x,x.kind=='Mixed',[],'main')
  for tag,st in [('stage',['adj','same','confidence','hidden','fresh','depth']),('token',['delayed_id','adj','same'])]:
   y=v[v.type.isin(['neither',name])]
   add(name+'_'+tag,y,y.kind=='Mixed',st,'location')
 for kind,x in g.groupby('kind'):
  add(kind+'_immediate',x,x.immediate,[],'after')
  a0=x[x.new]
  add(kind+'_postfall',a0,a0.postfall,[],'after')
  if src in ['H82','H35','Rank']:
   add(kind+'_peer',a0[a0.masks>2],a0[a0.masks>2].peer,[],'after')
save(pd.concat(units),'replicate_tasks.csv.gz')
t=holm(pd.DataFrame(tests));save(t,'replicate_tests.csv')
print(t.query("contrast in ['opened_stage','same_token_adj','opened','delayed'] and src in ['H115','H82']").round(4).to_string(index=False))
h=source(119,'input/h117_h17_checks.csv.gz')
v=source(119,'input/inventory.csv')
h=h[h.swap==1].merge(v[['key','clean','strict','swaps']],on='key',validate='m:1').sort_values(['key','pass_id'])
h['same']=h.old_id.eq(h.new_id);h['first_edit']=~h.key.duplicated()
h['changed']=(h.old_id!=h.old_final).astype(float).where(h.old_final.notna())
assert np.allclose(h.changed,h.changed_later,equal_nan=True)
save(h.groupby(['mode','clean','result','same','first_edit'],dropna=False).changed.agg(['size','count','mean']).reset_index(),'h17_rates.csv')
s=[];tests=[];units=[]
for m,g in h.groupby('mode'):
 src='H17'
 add('same_ID',g,g.same,[],'all')
 add('same_token_adj',g.assign(adj=g.distance.eq(1)),g.same,['old_id','adj'],'all')
 for sub,y in [('all',g),('first',g[g.first_edit])]:
  y=y[y.clean]
  for fld in ['same','changed']:
   f=y.groupby(['uid',fld]).agg(net=('native','mean'),after=('h17','mean'),edits=('pass_id','size')).reset_index()
   for value,z in f.groupby(fld):
    s.append(dict(mode=m,subset=sub,flag=fld,value=value,tasks=len(z),edits=z.edits.sum(),wins=(z.after>z.net).sum(),losses=(z.after<z.net).sum()))
   if sub=='first':
    # independent across tasks within each mode
    from scipy.stats import fisher_exact
    z=y.dropna(subset=[fld])
    for native,goal in [(1,'loss'),(0,'win')]:
     j=z[z.native==native];mat=pd.crosstab(j[fld].astype(int),j.h17.ne(native).astype(int)).reindex(index=[0,1],columns=[0,1],fill_value=0)
     tests.append(dict(family='first_outcome',src='H17',mode=m,contrast=fld+'_'+goal,low=mat.iloc[0,1]/max(1,mat.iloc[0].sum()),high=mat.iloc[1,1]/max(1,mat.iloc[1].sum()),tasks=len(j),p=fisher_exact(mat.values).pvalue))
save(pd.DataFrame(s),'h17_outcomes.csv');save(holm(pd.DataFrame(tests)),'h17_tests.csv')
save(h[['uid','key','mode','block','pass_id','old_id','new_id','old_final','changed','same','clean','first_edit','result']],'h17_links.csv.gz')

save(pd.concat(units),'h17_contrast_tasks.csv.gz')

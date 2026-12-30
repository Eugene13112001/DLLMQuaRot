"""Native trace contrasts and prespecified-style matched diagnostics. Exploratory."""
from common import *
rng=np.random.default_rng(14101)
a=pd.read_csv('native.csv.gz')
assert len(a)==171953 and not a.duplicated(['key','n']).any()
a['kind']=np.array(['clean','token_only','Pure','Mixed'])[a.label]
a['badA']=a.a0!=a.abf;a['badB']=a.b_tok!=a.b_teacher
a['type']=np.select([a.badA & a.badB,a.badA,a.badB],['both','A_only','B_only'],'neither')
a['pair']=a.label>=2
assert ((a.badA|a.badB)[a.pair]==(a.label==3)[a.pair]).all()
a['adj']=(a.A-a.b_pos).abs()==1
a['same']=a.a0==a.b_tok
a['agree_final']=a.b_final==a.b_teacher
a['late']=(a.b_first>1)&a.b_changed.eq(1)
a['returned']=a.b_ever-a.b_changed
a['long']=a.block>=4096
a['depth']=pd.cut(a.block,[0,1024,4096,8192,16384,np.inf],right=False,labels=False)
a['confidence']=pd.cut(a.b_p,[-1,.2,.3,.4,.5,.56,1],labels=False)
a['mask_band']=pd.cut(a.masks,[0,4,8,16,24,32],labels=False)
a['gap_band']=pd.cut(a.gap,[-1,0,.005,.01,.015,1],labels=False)
a['fresh']=a.b_prior.eq(1)
a['shift']=a.b_p-a.b_prev
a['decline']=a.b_p<a.b_prev
a['other_error']=a.c_tok.ne(a.c_teacher)
a['net']=a.agree_final.astype(int)-(~a.badB).astype(int)
a['retained']=a.b_immediate*a.b_changed
a['domain']=np.where(a.uid.str.contains('code|lcb'),'code','math')
cols=['b_changed','b_immediate','b_ever','returned','late','retained','b_wait','badA','badB','agree_final','net','b_p','b_rank','adj','same','fresh','masks','gap']
groups=['src','mode','kind']
def summarize(b,k,n):
 z=b.groupby(k)
 save(z[[c for c in cols if c not in k]].mean().join(z.size().rename('rows')).join(z.uid.nunique().rename('tasks')).reset_index(),n+'.csv')
summarize(a,groups,'native_rates')
summarize(a,groups+['type'],'native_types')
summarize(a,groups+['depth'],'native_depth')
summarize(a,groups+['domain'],'native_domain')
summarize(a[a.b_prior>=0],groups+['fresh'],'native_prior')
tests=[];units=[]
def add(code,df,flag,metric='b_changed',strata=(),fam='baseline'):
 u=df.assign(group=np.asarray(flag,int)).groupby(['uid',*strata,'group'])[metric].mean().unstack().reindex(columns=[0,1]).dropna()
 if len(strata):u=u.groupby(level=0).mean()
 if not len(u):return
 u.columns=['low','high'];u['diff']=u.high-u.low
 units.append(u.reset_index().assign(src=src,mode=m,contrast=code,metric=metric))
 tests.append(dict(family=src+'_'+fam,src=src,mode=m,contrast=code,metric=metric,low=u.low.mean(),high=u.high.mean(),**mean_test(u['diff'],rng)))
for (src,m),g in a[a.src!='alternate'].groupby(['src','mode']):
 p=g[g.pair];both=g[g.b_rank==2]
 for q in ['b_changed','b_immediate','b_ever','returned','late','b_wait']:
  add('mixed_minus_pure',p,p.badA|p.badB,q)
 for field,cat in [('badA','A_only'),('badB','B_only'),('badB','both')]:
  u=p[p.type.isin([cat,'neither'])]
  add(cat+'_minus_Pure',u,u.type==cat,fam='location')
 u=p[p.type.isin(['A_only','B_only'])]
 add('B_only_minus_A_only',u,u.badB,fam='location')
 for cat in ['Pure','Mixed']:
  d=p[p.kind==cat]
  for name,flag in [('adjacent','adj'),('same_prediction','same'),('length_4k','long'),('prior_switch','fresh'),('falling','decline')]:
   v=d[d.b_prior>=0] if name in ['prior_switch','falling'] else d
   add(cat+'_'+name,v,v[flag],fam='drivers')
  for name,flag,strata in [('adjacent','adj',['same','mask_band','confidence','fresh']),('same_prediction','same',['adj','mask_band','confidence','fresh']),('prior_switch','fresh',['adj','same','mask_band','confidence']),('length_4k','long',['adj','same','mask_band','confidence','fresh'])]:
   v=d[(d.b_rank==2)&(d.b_prior>=0)]
   add(cat+'_'+name+'_matched',v,v[flag],strata=strata,fam='matched_drivers')
 for sl,v in [('all',both),('no_ties',both[(both.bftie==0)&(both.qtie==0)]),('complete',both[both.complete==1])]:
  for cat in ['neither','B_only','A_only','both']:
   u=v[v.type==cat]
   for tag,st in [('raw',[]),('matched',['adj','same','confidence','mask_band','fresh'])]:
    add('order_'+sl+'_'+cat+'_'+tag,u,u.pair,strata=st,fam='specific_'+sl)
 for kind in ['Pure','Mixed']:
  v=p[(p.kind==kind)&p.c_p.notna()&((p.b_p-p.c_p).abs()<=.02)&(p.badB==p.other_error)]
  t=v.assign(d=v.b_changed-v.c_changed).groupby('uid')[['b_changed','c_changed','d']].mean()
  tests.append(dict(family=src+'_same_state',src=src,mode=m,contrast=kind+'_vs_nearby',metric='b_changed',low=t.c_changed.mean(),high=t.b_changed.mean(),**mean_test(t.d,rng)))
u=pd.concat(units,ignore_index=True);save(u,'native_contrast_tasks.csv.gz')
for (src,name,metric),g in u.groupby(['src','contrast','metric']):
 if src!='H115':continue
 v=g.pivot(index='uid',columns='mode',values='diff').reindex(columns=['Q','K']).dropna()
 if len(v)<10:continue
 tests.append(dict(family='interaction',src=src,mode='Q-K',contrast=name,metric=metric,high=v.Q.mean(),low=v.K.mean(),**mean_test(v.Q-v.K,rng)))
t=holm(pd.DataFrame(tests))
save(t,'native_tests.csv')
print(t.query("src=='H115' and metric=='b_changed' and mode!='Q-K' and contrast in ['mixed_minus_pure','A_only_minus_Pure','B_only_minus_Pure','order_all_neither_matched','Pure_prior_switch_matched','Pure_adjacent_matched','Pure_same_prediction_matched','Pure_length_4k_matched']").round(5).to_string(index=False))

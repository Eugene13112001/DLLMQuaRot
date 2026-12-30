"""H148 native coverage. No interpolation of absent BF16 labels."""
from pathlib import Path
import os,json,numpy as np,pandas as pd
from regression import save
os.chdir(Path(__file__).parent)
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False)
u=pd.read_csv('outcomes.csv')
assert a.tag.is_unique and not u.duplicated(['uid','mode']).any()
assert len(a)==1412 and len(g)==171953 and len(u)==1714
assert not g.duplicated(['tag','n']).any() and g.label.isin([0,1,2,3]).all()
assert np.array_equal(a.gates,g.groupby('tag').size().reindex(a.tag,fill_value=0))
assert np.allclose(u.h17-u.native,u.delta,equal_nan=True)
assert u.loc[u.clean,['native','h17']].notna().all().all()
a['role']=np.select([a.training,a.primary.eq(0),a.src.isin(['H82','H94'])],['training','duplicate','other_source'],'native')
checks=a.merge(u.dropna(subset=['tag'])[['tag','native','h17','clean','uid','mode','native_len']],on='tag',how='left',suffixes=('','_119'),validate='1:1')
v=checks[checks.clean.eq(True)]
assert (v.uid==v.uid_119).all() and (v['quant']==v['mode']).all() and (v.length==v.native_len).all()
assert (v.native==v.native_119).all() and (v.h17==v.h17_119).all()
save(checks.groupby(['role','bench','quant','platform','complete'],dropna=False).agg(n=('tag','size'),gates=('gates','sum'),clean=('clean',lambda s:s.eq(True).sum())).reset_index(),'inventory.csv')
d=u[['uid','mode','bench','native','h17','delta','clean','strict','native_len','native_terminal','tag','conditional','swap0_block','swaps']].merge(a[['tag','role','complete','gates','src']],on='tag',how='left',validate='m:1')
d['role']=d.role.fillna('no_log')
d['term']=d.native_terminal.fillna(0)>0
assert d.tag.dropna().is_unique
assert (d[d.clean].delta.isin([-1,0,1])).all()
# Only compare native decisions at H115 audit sites. order and value overlap for mixed.
g['ncheck']=1
for col,labs in [('value',[1,3]),('mixed',[3]),('only',[1]),('pure',[2,])]:
    g[col]=g.label.isin(labs).astype(int)
fields=['ncheck','value','mixed','only','pure']
assert (g.value==g.mixed+g['only']).all()
t=g.merge(a[['tag','length']],on='tag',validate='m:1')
# Reproduce H147 prefix (full blocks) and band (block start); relative windows end at shared length.
def rates(data,ix,name):
 r=data.loc[ix].groupby('tag')[fields].sum()
 r[fields[1:]]=r[fields[1:]].div(r.ncheck,axis=0)
 return r.add_prefix(name+'_')
for name,ix in {'pre':t.block+32<=1024,'early':t.block<1024,'mid':t.block.between(1024,4095),'late':t.block.between(4096,8191),'all':t.block.ge(32)}.items():
 d=d.join(rates(t,ix,name),on='tag')
d['common_len']=d.groupby('uid').native_len.transform('min')
t=t.merge(d[['tag','common_len']].dropna(),on='tag')
for name,ix in [('r1',t.block+32<=t.common_len/3),('r3',(t.block>=2*t.common_len/3)&(t.block+32<=t.common_len))]:
 d=d.join(rates(t,ix,name),on='tag')
d['usable']=d.clean&d.role.eq('native')&d.gates.gt(0)
save(d,'panel.csv.gz')
p=d[d['mode']=='Q'].merge(d[d['mode']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
p=p.copy()
p['state']=(p.native_Q.fillna(-1).astype(int).astype(str)+p.native_K.fillna(-1).astype(int).astype(str))
p['gap']=p.delta_Q-p.delta_K
p['clean']=p.clean_Q&p.clean_K
p['strict']=p.strict_Q&p.strict_K
p['native_pair']=p.usable_Q&p.usable_K
p['noterm']=~(p.term_Q|p.term_K)
p['minlen']=p[['native_len_Q','native_len_K']].min(axis=1)
assert len(p)==857 and p.clean.sum()==816
for nm,left,right,bound in [('prefix',None,'pre',1024),('mid','early','mid',0),('late','early','late',0),('thirds','r1','r3',0),('total',None,'all',0)]:
 use=p.native_pair&(p.minlen>=bound)
 for q in ['Q','K']:
    use&=p[right+'_ncheck_'+q].gt(0)
    if left:use&=p[left+'_ncheck_'+q].gt(0)
 p[nm]=use
p['full_late']=p.late&p.minlen.ge(8192)
p['late5']=p.late&p[['early_ncheck_Q','early_ncheck_K','late_ncheck_Q','late_ncheck_K']].min(axis=1).ge(5)
p['prefix_no_term']=p.prefix&p.noterm
p['late_no_term']=p.late&p.noterm
p['thirds_no_term']=p.thirds&p.noterm
save(p,'pairs.csv.gz')
old=pd.read_csv('paired147.csv.gz')
old=old[old.window_Q.eq(1024)&old.delta_Q.notna()&old.delta_K.notna()].set_index('uid').sort_index()
new=p[p.prefix].set_index('uid').sort_index()
assert len(new)==268 and new.index.equals(old.index)
for q in 'QK':
 for k in ['native','h17','delta','value']:
    assert np.allclose(new[('pre_' if k=='value' else '')+k+'_'+q],old[k+'_'+q])
print(d.groupby(['role','clean']).size())
for k in ['clean','strict','native_pair','prefix','mid','late','full_late','late5','thirds','total','late_no_term']:
 z=p[p[k]]
 print(k,len(z),z.state.value_counts().to_dict(),z.bench.value_counts().to_dict())
print(d.groupby(['mode','clean','usable']).size())

"""H149. Detect on frozen native histories, blind to the correctness value."""
import pandas as pd,numpy as np,os,json,hashlib
from pathlib import Path
from regression import save
os.chdir(Path(__file__).parent)
for name,h in json.loads(Path('inputs.json').read_text()).items(): assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
cfg=json.loads(Path('protocol.json').read_text())
rng=np.random.default_rng(cfg['seed'])
a=pd.read_csv('traces.csv')
g=pd.read_csv('gates.csv.gz',low_memory=False).sort_values(['tag','n'])
assert len(a)==1412 and len(g)==171953 and not g.duplicated(['tag','n']).any()
assert (g.groupby('tag').size().reindex(a.tag,fill_value=0).values==a.gates.values).all()
a['reason']=np.select([a.training,a.primary.ne(1),a.src.isin(['H82','H94']),a.grade_conflict.eq(True)|a.conditional.eq(True),a.native.isna(),a.gates.lt(32)],['training','secondary','other_source','grade_or_budget','ungraded','short'],'eligible')
a['term']=a.native_terminal.fillna(0)>0
a['use']=a.reason.isin(['eligible','short'])
assert not a[a.use].duplicated(['uid','quant']).any()
save(a.groupby(['reason','platform','quant','bench']).agg(n=('tag','size'),gates=('gates','sum')).reset_index(),'coverage.csv')
g['value']=g.label.isin([1,3]).astype(int)
g['depth']=g.block+32-g.hidden
assert g.groupby('tag').depth.diff().dropna().gt(0).all()
g['i']=g.groupby('tag').cumcount()+1
g['cum']=g.groupby('tag').value.cumsum()
g['rate']=g['cum']/g.i
g['pure']=g.label.eq(2).astype(int)
for w in [8,16,32]:
 z=g.groupby('tag')['cum']
 u=z.shift(w,fill_value=0);v=z.shift(2*w,fill_value=0)
 g['prior'+str(w)]=u/(g.i-w).clip(lower=1)
 g['prev'+str(w)]=u-v;g['cur'+str(w)]=g['cum']-u
 g['jump'+str(w)]=(g['cum']-2*u+v).where(g.i>=2*w)
 g['span'+str(w)]=g.depth-g.groupby('tag').depth.shift(2*w-1)
g['hit']=g.jump16.ge(3).astype(int)
g['first']=g.hit.eq(1)&g.groupby('tag').hit.cumsum().eq(1)
g['first_i']=g.tag.map(g.loc[g['first']].set_index('tag').i)
save(g[['tag','n','block','i','depth','value','cum','rate','prior16','prev16','cur16','jump16','span16','first','first_i','jump8','jump32','prior8','prior32']],'history.csv.gz')
first=g[g['first']][['tag','i','depth','n','prev16','cur16','jump16','span16','rate','prior16']]
a=a.merge(first,on='tag',how='left',validate='1:1')
a['alarm']=a.i.notna().astype(int)
a['value_rate']=a.tag.map(g.groupby('tag').value.mean())
a['peak']=a.tag.map(g.groupby('tag').jump16.max())
a['max_depth']=a.tag.map(g.groupby('tag').depth.max())
# Fixed total event count, scan includes every admissible step. The null is exchangeability only.
S=cfg['scan_shuffles']
perms=[]
for tag,x in g.groupby('tag'):
 if len(x)<32:continue
 y=x.value.to_numpy(dtype=np.int16)
 projected=x.jump16.max()
 if not y.any() or y.all():
    peak=np.zeros(S,dtype=np.int16)
 else:
    seq=rng.permuted(np.broadcast_to(y,(S,len(y))),axis=1)
    cs=np.empty((S,len(y)+1),dtype=np.int16);cs[:,0]=0
    np.cumsum(seq,axis=1,dtype=np.int16,out=cs[:,1:])
    peak=(cs[:,32:]-2*cs[:,16:-16]+cs[:,:-32]).max(axis=1)
 perms.append([tag,(peak>=3).mean(),(1+(peak>=projected).sum())/(1+S),peak.mean(),np.quantile(peak,.95)])
a=a.merge(pd.DataFrame(perms,columns=['tag','null_alarm','scan_p','null_peak','peak95']),on='tag',how='left',validate='1:1')
assert (a.scan_p.notna()==a.gates.ge(32)).all()
a['scan_bh']=np.nan
for q,x in a[a.reason.eq('eligible')].groupby('quant'):
 j=x.scan_p.sort_values()
 a.loc[j.index,'scan_bh']=np.minimum.accumulate((j.values*len(j)/np.arange(1,len(j)+1))[::-1])[::-1].clip(max=1)
save(a,'events.csv')
print(a.groupby(['reason','quant']).agg(n=('tag','size'),checks=('gates','sum'),alarms=('alarm','sum'),expected=('null_alarm','sum')).round(2))
print('Detection finished')

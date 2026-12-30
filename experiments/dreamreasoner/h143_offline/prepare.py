"""Freeze all H141 contrasts and H142 out-of-task predictions. No refit."""
import numpy as np,pandas as pd,os,json,hashlib,sys,platform
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D)
hashes={}
def read(h,name):
 d=D.parent/f'h{h}_offline'
 sums={v[66:]:v[:64] for v in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
 f=d/name
 assert hashlib.sha256(f.read_bytes()).hexdigest()==sums[name]
 hashes[f'H{h}/'+name]=sums[name]
 return pd.read_csv(f,low_memory=False)
def save(x,k):
 pd.DataFrame(x).to_csv(k,index=False,float_format='%.14g',lineterminator='\n',compression={'method':'gzip','mtime':0} if k.endswith('.gz') else None)
if __name__=='__main__':
 t=read(141,'forks.csv.gz')
 h=read(142,'branches.csv.gz')
 z=read(142,'scores.csv.gz')
 a=read(142,'averages.csv.gz')
 features=read(142,'features.csv.gz')
 s=read(142,'splits.csv.gz')
 assert s.groupby(['seed','uid']).fold.nunique().max()==1
 c=z[(z.target=='merge')&(z.subset=='all')&(z.route=='cross')].copy()
 assert c.src.ne(c['mode']).all() and c.groupby('idx').seed.nunique().eq(3).all()
 sd=c.pivot(index='idx',columns='seed',values='C').add_prefix('seed_')
 pred=a.query("target=='merge' and subset=='all'").pivot(index='idx',columns='route',values='C')
 assert np.allclose(sd.mean(axis=1),pred.cross,atol=1.e-10)
 join=['uid','id','state','mode','kind','ref','source','masks','pick','exact','extra','bl','step','A','B']
 f=t.drop(columns='route').merge(h[join+['idx','isolated','domain','early','merge','durable','final','ambiguous','amb_final','leader','top_two']],on=join,validate='1:1')
 f=f.join(pred,on='idx').join(sd,on='idx').copy()
 assert np.array_equal(f.state,features.state.values[f.idx])
 f['minp']=features.minp.values[f.idx]
 assert len(f)==3670 and f.state.nunique()==1944 and f.pick.sum()==1944
 assert f['final'].eq(1-f.local).all()
 assert f.delta.notna().equals(f.goldA.notna()&f.goldB.notna())
 assert np.allclose(f.goldB-f.goldA,f.delta,equal_nan=True)
 assert f[['cross','within','pooled']].ge(0).all().all() and f.cross.le(1).all()
 f['graded']=f.delta.notna()
 f['eligible']=(f.masks>2)&f.kind.isin(['Pure','Mixed'])
 f['main143']=f.pick&f.leader&f.eligible
 f['risk']=1-f.cross
 f['high']=f.cross.lt(.35)
 f['band']=np.select([f.high,f.cross.ge(.65)],['high','low'],'mid')
 f['flip']=f.delta.abs()
 f['fix']=f.delta.where((f.goldA==0)&f.graded)
 f['harm']=(-f.delta).where((f.goldA==1)&f.graded)
 f['sign']=(f.delta>0).astype(float).where(f.flip==1)
 f['issue']=f.groupby('state').delta.transform('nunique')>1
 f['strict']=f.isolated&(f.review==0)
 f['no_follow']=f.strict&f.free.eq(99999)
 f['available_pick']=f.id.isin(f[f.graded].sort_values(['pick','exact','primary','id'],ascending=[False,False,False,True]).drop_duplicates('state').id)
 f['per_state']=1/f.groupby('state').delta.transform('count').clip(lower=1)
 f['reverse']=np.where(f.ref.eq('A'),-f.delta,f.delta)
 f['changeA']=f.a_changed
 f['changeB']=f.b_changed
 match=read(142,'transfer.csv.gz').set_index('id')
 d=f[f.pick&f.eligible]
 assert len(match)==len(d) and np.allclose(match.loc[d.id].C,d.cross)
 f['det_pair']=f.state.map(dict(zip(match.state,match.deterministic_pair)))
 # Document linkage for all natural and forced continuation controls.
 q=read(141,'forced.csv')
 ctrl=q.merge(f[['id','state','risk','high','band','pick','goldA','goldB','masks','delta']],on='id',validate='1:1')
 assert (ctrl.goldA==ctrl.correct_A).all() and (ctrl.goldB==ctrl.correct_B).all()
 ctrl['held_delta']=ctrl.correct_C-ctrl.correct_E
 ctrl['component']=ctrl.delta-ctrl.held_delta
 save(ctrl,'fixed_values.csv')
 save(f,'branches.csv.gz')
 save(f[f.main143 & f.graded],'main.csv.gz')
 cols=['id','uid','mode','kind','source','bl','step','A','B','cross','risk','band','goldA','goldB','delta','merge','final','exact','extra','free','left','right','ln','rn','state']
 save(f[f.main143 & f.flip.eq(1)][cols].sort_values(['mode','kind','risk'],ascending=[True,True,False]),'changed_answers.csv')
 save(f[~f.graded][cols],'missing_grades.csv.gz')
 rows=[]
 for group,g in [('raw',f),('picked',f[f.pick]),('available',f[f.available_pick]),('main',f[f.main143]),('strict',f[f.main143&f.strict]),('all_scored',f[f.graded]),('two_masks',f[f.masks==2])]:
  for by in [['mode','kind'],['source'],['ref'],['domain'],['band'],['mode','kind','band'],['mode','kind','domain']]:
   for vals,v in g.groupby(by):
    rows.append(dict(group=group,by='+'.join(by),level='/'.join(map(str,vals)),rows=len(v),states=v.state.nunique(),tasks=v.uid.nunique(),graded=v.graded.sum(),unknown=len(v)-v.graded.sum(),fix=(v.delta==1).sum(),harm=(v.delta==-1).sum(),net=v.delta.sum(),tasks_graded=v.uid[v.graded].nunique()))
 save(rows,'coverage.csv')
 coverage=dict(rows=len(f),states=f.state.nunique(),tasks=f.uid.nunique(),graded=f.graded.sum().item(),graded_states=int(f[f.graded].state.nunique()),multiple_outcomes=f[f.issue].state.nunique(),main=f.main143.sum().item(),graded_main=int((f.main143&f.graded).sum()),graded_main_tasks=f[f.main143&f.graded].uid.nunique(),hashes=hashes,versions=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__))
 Path('input.json').write_text(json.dumps(coverage,indent=2))
 print({k:v for k,v in coverage.items() if k!='hashes'})
 print(f[f.main143&f.graded].groupby(['mode','kind','band']).agg(n=('uid','size'),tasks=('uid','nunique'),fixed=('fix','sum'),lost=('harm','sum'),net=('delta','sum')))

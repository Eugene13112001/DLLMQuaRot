"""Build three disjoint roles and link historical A/B outcomes to pre-choice trajectories."""
from extract import O,R,I,checked,sha,js,gzip,np,pd,Path
import hashlib
def main():
    inv=pd.read_csv(O/'inventory.csv')
    data=[]
    for r in inv.itertuples():
        path=O/'parts'/(r.key+'.csv.gz')
        assert sha(path.read_bytes())==r.part_sha
        if not r.slots: continue
        z=pd.read_csv(path)
        assert np.isfinite(z.drift35).equals(z.lag.gt(0))
        data.append(z[z.lag.gt(0)].copy())
    d=pd.concat(data,ignore_index=True).merge(inv[['key','uid','src','mode','domain']],on='key',validate='m:1')
    assert not d.duplicated(['key','n','pos']).any()
    d['role']=np.select([d['rank']==0,d['rank']==1],['leader','runner'],default='other')
    d['adjacent']=d.lag.eq(1)
    d['stable']=d.lag_flip.eq(0)&d.last_flip.eq(0)
    d['confident']=d.p.gt(.30)
    d['joint_high']=d.p.gt(.30)&d.prevp.gt(.30)&d.stable
    d['actual']=d.deferred.eq(1)
    d['point']=np.arange(len(d))
    d.to_csv(O/'temporal.csv.gz',index=False,compression={'method':'gzip','compresslevel':1},float_format='%.10g')
    print('Repeated positions',len(d),'tasks',d.uid.nunique())
    print(d[d.actual].groupby(['role','kind']).agg(n=('point','size'),adj=('adjacent','sum'),high=('joint_high','sum'),changed=('revised','sum')))
    idx=checked('h124_offline','pairs.csv.gz')
    p=pd.read_csv(R/'h107_offline/pairs.csv.gz',low_memory=False)
    m=p[p.hkey.notna()&p.source.eq('historical')].copy()
    a=checked('h123_offline','input/branches.csv.gz')
    j='source fid left right ln rn A B uid mode'.split()
    m=m.merge(a[j+['id']],on=j,validate='1:1')
    m=m.merge(idx[['id','exact','same_history','delta','primary']],on='id',suffixes=('','_ref'),validate='1:1')
    assert np.allclose(m.delta,m.delta_ref,equal_nan=True) and (m.primary==m.primary_ref).all()
    # Do not transfer a temporal history across traces with different histories in this block.
    required=set()
    for k,n in [('left','ln'),('right','rn'),('hkey','hn')]:required.update(zip(m[k],m[n]))
    histories={}
    for line in gzip.open(R/'h107_offline/states.jsonl.gz'):
        v=js.loads(line)
        kn=(v['key'],v['n'])
        if kn in required:
            histories[kn]=sha(js.dumps([v[x] for x in ('bl','step','h','t','p','q','past')]))
    assert len(histories)==len(required)
    m['aligned']=[histories[r.left,r.ln]==histories[r.right,r.rn]==histories[r.hkey,r.hn] for r in m.itertuples()]
    z=d[d.role.eq('leader')].rename(columns={'key':'hkey','n':'hn','pos':'A','token':'ta','kind':'gate_kind'})
    assert not z.duplicated(['hkey','hn']).any()
    cols='id fid left right ln rn hkey hn uid mode kind A B ta delta goldA goldB delayedA flipA primary exact aligned clean single'.split()
    x=m[cols].merge(z,on=['uid','mode','hkey','hn','A','ta'],how='left',validate='m:1')
    assert x.point.notna().sum()==m.set_index(['hkey','hn']).index.isin(z.set_index(['hkey','hn']).index).sum()
    x['valid']=x.aligned & x.point.notna() & x.delta.notna()
    x.to_csv(O/'outcomes.csv.gz',index=False)
    y=x[x.valid].sort_values(['primary','clean','id'],ascending=[False,False,True]).drop_duplicates('fid')
    print('Linked / temporal / aligned graded / distinct',len(x),x.point.count(),x.valid.sum(),len(y))
    print(y.groupby(['mode','kind']).delta.value_counts())
    print('Pairs exact history',y.exact.sum(),'single',y.single.sum())
    print('unique',len(d[d.actual].uid.unique()))
if __name__=='__main__':main()

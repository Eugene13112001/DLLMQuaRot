"""Independent checks for the frozen H182 release."""
from audit import *
def verify():
    sources=pd.read_csv(O/'sources.csv.gz',dtype={'ref':str})
    a=pd.read_csv(O/'contrasts.csv.gz')
    assert len(a)==6696 and a.groupby('state').size().eq(4).all()
    assert a.groupby('state').uid.nunique().max()==1
    assert np.allclose(a.dk+a.dv+a.interaction,a.g-a.f)
    assert np.isfinite(a[['f','sk','sv','g']]).all().all()
    assert np.allclose(a.g[a.changed_tokens==0],a.R_target[a.changed_tokens==0],atol=2e-6)
    with zipfile.ZipFile(DL/'h180_ab.zip') as z:
        for i in [0,334,1026,1673,*np.random.default_rng(1281).choice(1674,30,replace=False)]:
            d=j.loads(gzip.decompress(z.read('results/%04d.json.gz'%i)))
            bf=d['rows']['BF_ZZ_ZZ']
            for row in a[a.job==i].itertuples():
                ix=[d['hidden'].index(x) for x in [row.i,row.j]]
                assert ix[0]!=ix[1]
                p=np.array(bf['top2_p'])[:,0]
                assert np.allclose(p[ix],np.sort(p)[-2:][::-1])
                target=d['rows'][row.mode+('_XX_XX' if row.case=='A' else '_XX_YY')]
                assert np.allclose(np.log(target['bf_tokens_p'])[ix]@[1,-1],row.g)
                assert [bf['top2_ids'][k][0] for k in ix]==[row.ti,row.tj]
    h144=pd.read_csv(H/'inputs144.csv.gz')
    assert set(zip(h144.state,h144['mode']))==set(map(tuple,sources.loc[sources.source=='144',['context','mode']].values))
    b=pd.read_csv(O/'branches.csv')
    raw=pd.read_csv(H/'all168_layers.csv.gz')
    assert len(raw)==6336
    for ch,key in [('K','prefix_keys'),('V','prefix_values')]:
        u=raw[raw.patch==key].drop_duplicates(['state','layer']).groupby('state').dm.sum()
        assert np.allclose(b.state.map(u),b[ch+'patch'])
    assert len(b)==78 and b.uid.nunique()==19 and (b.delta!=0).sum()==9
    assert b.loc[b.delta!=0,['AD_same','BC_same']].eq(1).all().all()
    assert (b.B-b.A).equals(b.delta)
    pilot=pd.read_csv(W/'pilot_states.csv')
    assert len(pilot)==76 and pilot.uid.nunique()==19
    base=sources[sources.source!='180C']
    assert len(set(base.context))==1809 and base[base.masks>=2].context.nunique()==1807
    assert not set(base.context)&set(sources[sources.source=='180C'].context)
    a0=a.query('case=="A" and mode==origin').set_index('job')
    r=pd.read_csv(O/'one_shot.csv.gz')
    assert len(r)==4*1674 and r.groupby('input_id').arm.nunique().eq(4).all()
    assert r.input_id.map(a0.native_flip).eq((r.kind!='same').astype(int)).all()
    assert r.loc[r.ready,'direct'].all() and not r.loc[r.ready,'conflict'].any()
    assert r.loc[~r.ready,'job'].nunique()==913
    assert r.query('not ready and kind!="same" and arm in ["A","B"]').job.nunique()==725
    s=pd.read_csv(O/'graded_tasks.csv')
    assert len(s)==867 and s.h17.count()==854 and s.uid.nunique()==724
    tests=pd.read_csv(O/'tests.csv')
    assert len(tests)==93 and tests.holm.between(0,1).all()
    for _,g in tests.groupby('family'):
        p=g.sort_values('p')
        assert np.allclose(np.minimum(1,np.maximum.accumulate(p.p.values*np.arange(len(g),0,-1))),p.holm)
    for m in 'QK':
        v=a[(a.case=='A')&(a['mode']==m)]
        y=v.groupby('uid').agg({'dk':lambda u:abs(u).mean(),'dv':lambda u:abs(u).mean()})
        assert np.isclose((y.dk-y.dv).mean(),tests.loc[(tests['mode']==m)&(tests.endpoint=='A_absK_minus_absV'),'effect'].item())
    print('H182 OK | fixed contrasts, outcomes, patches, replay plan, 93 tests')
if __name__=='__main__':verify()

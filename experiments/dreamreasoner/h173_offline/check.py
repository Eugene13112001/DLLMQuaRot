"""Additional task contrasts and independent verification of H173 outputs."""
from analysis import *
import json,sys,scipy,hashlib,zipfile
from pathlib import Path
from scipy.stats import binomtest
csv=lambda k:pd.read_csv(O/(k+'.csv'))
def cross():
    w=csv('h168_state_means')
    outcomes=['abs_dm','abs_dtrue','abs_dconf']
    d=w.groupby(['uid','mode','channel'])[outcomes].mean().unstack()
    a=(d.xs('K',level='channel',axis=1)-d.xs('V',level='channel',axis=1))
    table(a.reset_index(),'channel_by_task')
    b=a.unstack()
    # Resample shared task ids together. Unpaired tasks enter each mode's own mean only.
    ix=rng.integers(len(b),size=(20000,len(b)))
    rows=[]
    for c in outcomes:
        p=b[c].dropna()
        assert len(p)==3 and len(b)==19
        t=b[c].to_numpy();assert b[c].columns.tolist()==['K','Q']
        z=np.nanmean(t[ix],axis=1);v=z[:,1]-z[:,0]
        diff=b[c].Q.mean()-b[c].K.mean()
        low,high=np.quantile(v,[.025,.975])
        matched=p.Q-p.K
        rows.append(dict(family='unmatched',metric=c,tasks=len(b),delta=diff,lo=low,hi=high,
             p=2*ndtr(-abs(diff/v.std(ddof=1))),common=len(p),paired_delta=matched.mean(),
             paired_positive=(matched>0).sum(),sign_p=binomtest(int((matched>0).sum()),len(p)).pvalue))
    table(holm(rows),'channel_cross')
    print(holm(rows).round(6).to_string(index=False))
    h=read('h168_states').drop_duplicates('state')
    p=read('h168_patches')
    p=p[p.patch.str.startswith('prefix')].merge(h[['id','qmax','qnow','qtop','target','equation','masks']],on='id',validate='m:1')
    p['both_high']=(p.qmax>.91)&(p.pmax>.91)&p.qnow.eq(1)
    p['entry_high']=(p.pmax>.91)&p.qnow.eq(0)
    p['unknown']=(p.pmax<=.91)&p.masks.gt(1)
    p['certain_fix']=p.both_high&p.correct_change.eq(1)
    table(p.groupby(['mode','patch'])[['both_high','entry_high','unknown','certain_fix']].sum().reset_index(),'threshold_evidence')
    table(p[p.certain_fix],'threshold_cases')
    # Separate physical magnitudes from output sensitivity and equal task weights.
    s=read('h144_states')
    e=[]
    for m,t in s.groupby('mode'):
        for f in ['K','V']:
            share=t[f+'_propagated_sq']/t[f+'_total_sq']
            local=t[f+'_local_sq']/t[f+'_total_sq']
            cross=t[f+'_cross_sq']/t[f+'_total_sq']
            np.testing.assert_allclose(share+local+cross,1.)
            u=pd.DataFrame(dict(uid=t.uid,propagated=share,local=local,cross=cross)).groupby('uid').mean()
            v=u.values[rng.integers(len(u),size=(10000,len(u)))].mean(axis=1)
            for i,k in enumerate(u):
                lo,hi=np.quantile(v[:,i],[.025,.975])
                e.append(dict(mode=m,channel=f,part=k,mean=u[k].mean(),lo=lo,hi=hi))
    table(e,'energy_fractions')
    print(pd.DataFrame(e).round(4).to_string(index=False))
def check():
    a=read('h144_states');d=read('h144_heads');h=read('h144_positions')
    assert len(a)==118 and len(h)>0
    for m in 'QK':
        for k,f in [('K','keys'),('V','values')]:
            t=d[(d['mode']==m)&(d.field==f)].groupby('input_sha')[['total_sq','bf_sq']].sum()
            g=a[a['mode']==m].set_index('input_sha').loc[t.index]
            np.testing.assert_allclose(np.sqrt(t.total_sq/t.bf_sq),g[k+'_total'])
    by=h.assign(flip=h.qt!=h.bt).groupby(['input_sha','mode']).flip.mean()
    np.testing.assert_allclose(by,a.set_index(['input_sha','mode']).loc[by.index,'token_rate'])
    s=read('h168_states')
    assert len(s)==88 and s.uid.nunique()==19 and s.state.nunique()==78
    p=read('h168_patches')
    assert len(p)==25344 and len(p[p.patch.str.startswith('prefix')])==6336
    v=csv('h168_events').query("scope=='unique'")
    assert v.patches.sum()==5616 and v.fixed.sum()==61 and v.spoiled.sum()==0
    assert set(csv('threshold_cases').id)=={'21E','31E'}
    assert csv('h168_flips').uid.nunique()==2
    for r in csv('tests').query("family=='direct_main'").itertuples():
        t=p[(p['mode']==r.mode)&p.patch.str.startswith('prefix')].drop_duplicates(['state','layer','patch'])
        g=t.groupby(['uid','patch'])[r.metric].mean().unstack()
        u=g.prefix_keys-g.prefix_values
        np.testing.assert_allclose(u.mean(),r.estimate)
        import itertools
        y=np.array([sum(v*w for v,w in zip(u,pat)) for pat in itertools.product([-1,1],repeat=len(u))])
        np.testing.assert_allclose((abs(y)>=abs(u.sum())-1e-12).mean(),r.p)
    for k in ['tests','h144_associations','channel_cross','h172_background']:
        for _,t in csv(k).dropna(subset='p').groupby('family'):
            t=t.sort_values('p')
            adj=np.minimum(1,np.maximum.accumulate(t.p.values*np.arange(len(t),0,-1)))
            np.testing.assert_allclose(t.holm,adj,atol=1e-10)
    r=csv('h172_background').query("scope=='all' and src=='H35'").set_index('mode')
    np.testing.assert_allclose(r.phi.sort_index(),[.0321856927316,.124254730418])
    assert len(read('matches144_172'))==64
    cert=dict(status='OK',H144_inputs=59,H144_heads=len(d),H168_all=len(p),H168_unique=78,H168_KV=int(v.patches.sum()),
        H172_records=int(read('coverage').rows.sum()),H172_distinct_within_sources=int(read('coverage').distinct.sum()),
        python=sys.version,scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,seed=17301)
    cert['sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
        [Path.home()/'Downloads/h144_summary.zip',Path('out/h168_diagnostics/H168_diagnostics88.zip'),Path('out/h168_diagnostics/jobs.json.gz'),Path('out/h172_offline/validation.json')]}
    (O/'validation.json').write_text(json.dumps(cert,indent=2),encoding='utf8')
    print(cert)
if __name__=='__main__':cross();check()

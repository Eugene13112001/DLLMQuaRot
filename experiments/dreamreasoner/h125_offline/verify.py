"""Replay each held-out score and independently check raw BF16 slots with --raw."""
from fit import *
import gzip,zipfile
from scipy.stats import mannwhitneyu
def raw_check(t):
    from extract import D,Z,U,js
    samples=[]
    for (s,q),g in t.groupby(['src','mode']):
        y=g[g.adjacent].iloc[0]
        read=lambda f:(D/y.key/f).read_bytes() if s=='H64' else Z.read(U+y.key+'/'+f)
        arr=np.frombuffer(read('hidden.bf16'),dtype='<u2')
        tr=[js.loads(l) for l in gzip.decompress(read('trace.jsonl.gz')).splitlines()]
        for x in g[g.key==y.key].sample(min(35,len(g[g.key==y.key])),random_state=125).itertuples():
            def vectors(n):
                b=tr[n-1]
                assert b['block']==x.block and x.pos in b['hidden']
                if s=='H64':
                    start=b['h64_index']*4*32*4096;slots=list(range(32))
                else:
                    cap=b['capture'];start=cap['offset']//2;slots=cap['positions']
                bits=arr[start:start+4*len(slots)*4096].reshape(4,len(slots),4096)[:,slots.index(x.pos)]
                return (bits.astype('uint32')*65536).view('float32').astype(float)
            a,b=vectors(x.prev_n),vectors(x.n)
            drift=1-(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
            assert np.allclose(drift,[getattr(x,'drift'+str(i)) for i in layers],atol=2e-5)
            first=next(v for v in tr[x.n:] if x.pos in v['chosen'])
            assert first['block']==x.block
            assert int(first['tokens'][first['hidden'].index(x.pos)]!=x.token)==x.revised
            samples.append(x.point)
    return len(samples)
def main():
    inv=pd.read_csv(O/'inventory.csv')
    assert inv.slots.sum()==798850 and inv['repeat'].sum()==170896
    for r in inv.itertuples():assert hashlib.sha256((O/'parts'/(r.key+'.csv.gz')).read_bytes()).hexdigest()==r.part_sha
    t,a=load()
    assert len(t)==148487 and len(a)==89
    tp=pd.read_csv(O/'predictions.csv.gz')
    pp=pd.read_csv(O/'threshold_predictions.csv')
    mm=pd.concat([pd.read_csv(O/(f+'models.csv'),dtype={'fold':str}) for f in ('','threshold_')])
    assert len(mm)==384 and len(list(M.glob('*.npz')))==len(mm)
    checked=0;rows=0
    for (group,target),z in mm.groupby(['group','target']):
        data=a if group=='answer' else t[t.role.eq('leader' if group=='threshold' else group)]
        data=data.set_index('point')
        pred=pp if group=='threshold' else tp[(tp.group==group)&(tp.target==target)]
        for r in z.itertuples():
            f=M/(r.model+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256
            with np.load(f,allow_pickle=False) as m:u=dict(m)
            tr=data.loc[u['ids']]
            assert set(tr.uid)==set(u['train_uid']) and len(tr)==r.rows
            assert r.train=='joint' or set(tr['mode'])=={r.train}
            assert not set(u['cols'])&set('uid kind revised delta wait deferred teacher mismatch next_change mode src gate'.split())
            if r.fold=='final':continue
            val=pred[pred.fold==int(r.fold)]
            if group=='threshold':val=val[val['mode']!=r.train]
            else:val=val[val.train==r.train]
            assert len(val)==r.tested and not set(tr.uid)&set(val.uid)
            if 'route' in val:assert not set(val[val.route=='cross']['mode'])&set(tr['mode'])
            x=data.loc[val.point].copy()
            if group=='threshold':
                for i,cut in enumerate(u['cuts']):
                    for l,c in zip(layers,cut):x[f'bin{l}_{i}']=(x[f'drift{l}']>c).astype(float)
            assert np.allclose(infer(x,u),val[r.method],atol=1.e-9,rtol=0)
            rows+=len(x);checked+=1
    v=tp.query("group=='leader' and route=='cross' and target=='revised'").merge(t[['point','revised']],on='point',validate='1:1')
    pos=v.dynamic[v.revised==1];neg=v.dynamic[v.revised==0]
    auc=mannwhitneyu(pos,neg).statistic/len(pos)/len(neg)
    assert len(v)==4434 and abs(auc-.6913)<.0001
    info=dict(traces=len(inv),models=len(mm),replayed=checked,checked_scores=rows,task_overlap=0,
              cross_auc=auc,raw_samples=raw_check(t) if '--raw' in sys.argv else None)
    print(info)
    (O/'validation.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()

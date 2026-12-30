"""Replay from weights and raw BF16 input rows, verify UID exclusions, cross-check AUC."""
from fit import *
from scipy.stats import mannwhitneyu
import scipy,platform,shutil,orjson
def main():
    counter=0
    li=[]
    for group in ['answer','temporal','leader','runner']:
        g=tab(group)
        o=pd.read_csv(O/f'{group}_oof.csv.gz')
        records=pd.read_csv(O/f'{group}_models.csv')
        info,w=column_info(g,group)
        assert not g['sample'].duplicated().any()
        assert len(o)==3*len(g)
        for j,r in enumerate(info):
            ix=w[:,j]>0
            assert np.array_equal(ix,((g.fold!=r['held'])&((r['train']=='joint')|(g['mode']==r['train']))&(g.aligned if group=='answer' else True)).to_numpy())
            assert not set(g.uid[ix])&set(g.uid[g.fold.eq(r['held'])])
        for method,path in records.groupby('method'):
            f=M/path.file.iloc[0]
            with np.load(f,allow_pickle=False) as m:
                assert np.array_equal(path.held,m['held']) and np.array_equal(path.train,m['train'])
                assert m['weight'].shape==(path.dim.iloc[0],18)
                assert np.isfinite(m['weight']).all()
                assert np.max(m['residual'])<.01
        for start in range(0,len(g),4096):
            sub=g.iloc[start:start+4096]
            for name,x in designs(sub,group):
                with np.load(M/f'{group}_{name}.npz',allow_pickle=False) as m:
                    # Independent float64 accumulation for a small slice in each batch.
                    pred=x@m['weight']+m['intercept']
                    assert np.allclose(pred[:8],x[:8].astype(float)@m['weight']+m['intercept'],atol=2e-5)
                for j,src in enumerate(['Q','K','joint']):
                    z=o.iloc[j*len(g)+start:j*len(g)+start+len(sub)]
                    assert (z.train==src).all() and (z['sample'].values==sub['sample'].values).all()
                    assert not (z.loc[z.route.eq('cross'),'mode']==src).any()
                    score=pred[np.arange(len(sub)),j*6+z.fold.to_numpy()]
                    assert np.allclose(z[name],score,atol=3e-5), (group,name,src,np.max(abs(z[name]-score)))
                    counter+=len(score)
        print('Replayed',group,len(g),counter,flush=True)
        li.append(records)
    a=tab('answer')
    x=vec('answer',a['sample'].to_numpy()).reshape(len(a),-1)*.5
    b=vec('alternative',a['sample'].to_numpy()).reshape(len(a),-1)*.5
    # Embed all support vectors in a separate archive with lossless original BF16 representation.
    np.savez_compressed(M/'supports.npz',**{k:np.memmap(C/(k+'.bf16'),dtype='<u2',mode='r').reshape(-1,4,4096) for k in ['answer','alternative']})
    with np.load(M/'supports.npz',allow_pickle=False) as m:
        for k in ['answer','alternative']:assert m[k].tobytes()==(C/(k+'.bf16')).read_bytes()
    with np.load(M/'answer_kernel.npz',allow_pickle=False) as m:
        pred=np.exp((x@x.T+b@b.T).astype(float)-2)@m['weight']+m['intercept']
        assert np.all(m['weight'][w0(a)==0]==0)
    with np.load(M/'leader_full.npz',allow_pickle=False) as m:
        risk=np.column_stack([scalars(a),x])@m['weight']+m['intercept']
    v=pd.read_csv(O/'extra.csv')
    for j in range(3):
        z=v.iloc[len(a)*j:len(a)*(j+1)]
        for label,s in [('kernel',pred),('risk',risk)]:
            assert np.allclose(z[label],s[np.arange(len(a)),6*j+a.fold],atol=2e-6)
            counter+=len(a)
    for i,rec in enumerate(column_info(a,'answer')[0]):
        li.append(pd.DataFrame([dict(**rec,method='kernel',group='answer',dim=32768,alpha=1.,column=i,file='answer_kernel.npz')]))
    models=pd.concat(li,ignore_index=True)
    models.to_csv(O/'model_index.csv',index=False)
    m=pd.read_csv(O/'metrics.csv')
    for role,method,sample in [('leader','full','all'),('answer','pair','aligned'),('runner','full','all'),('temporal','time','all')]:
        u=pd.read_csv(O/f'{role}_oof.csv.gz').query("route=='cross'")
        if role=='answer':u=u[u['sample'].isin(a.loc[a.aligned,'sample'])&u.y.ne(0)]
        p=u.loc[u.y==1,method];n=u.loc[u.y!=1,method]
        auc=mannwhitneyu(p,n).statistic/len(p)/len(n)
        assert np.isclose(auc,m[(m.group==role)&m.route.eq('cross')&m['sample'].eq(sample)&m.name.eq(method)&m['quant'].eq('all')&m.kind.eq('all')].auc.item())
    info=dict(files=models.file.nunique(),models=len(models),heldout_columns=int((models.held!=5).sum()),predictions=counter,task_overlap=0,
              max_residual=models.residual.max(),python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,orjson=orjson.__version__)
    (O/'validation.json').write_text(json.dumps(info,indent=2))
    print(info)
def w0(a):return column_info(a,'answer')[1]
if __name__=='__main__':main()

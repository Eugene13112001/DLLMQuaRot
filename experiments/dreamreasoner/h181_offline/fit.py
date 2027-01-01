"""Directional finite responses, matched ablations and grouped transfer."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import hashlib, json, zipfile, shutil
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from prepare import O,D,H,read173,sha,save

weights={}
splits=[]
predictions=[]
def fold(uid):
    return int(hashlib.sha256(('172:'+uid).encode()).hexdigest()[:10],16)%5

def data144():
    src=D/'H181_gram.npz'
    assert sha(src)=='838ae938cc0e78547d68219ea8a6933c6fb534cf052f000794748d0f4f2cb37f'
    shutil.copyfile(src,O/src.name)
    s=D/'h144_summary.zip'
    assert sha(s)=='65a0c0f37bf321c9ee31eff3f1010aaaaace6b95257adf63e048a0d6b1d507cc'
    z=zipfile.ZipFile(s)
    gram=np.load(src,allow_pickle=False)
    ss=read173('h144_states').set_index(['input_sha','mode'])
    rows=[]
    for h,m,h1,h2 in gram['index']:
        path='results/'+h+'/'
        checks=json.loads(z.read(path+'done.json'))
        assert h1==checks['tensors.npz'] and h2==checks['state.json']
        b=z.read(path+'state.json')
        assert hashlib.sha256(b).hexdigest()==h2
        a=json.loads(b)
        g=a['predictions']
        ref,cur=g['B'],g[m]
        p,q=[np.log(x['probs']) for x in [ref,cur]]
        i,j=np.argsort(-p,kind='stable')[:2]
        r=ss.loc[h,m]
        assert int(cur['tokens'][i]!=ref['tokens'][i])==r.token_bf
        row=dict(uid=a['uid'],state=h,mode=m,fold=fold(a['uid']),tie=int(r.tie),
            P_base=p[i]-p[j],P_target=q[i]-np.delete(q,i).max(),
            R_base=p[i]-p[j],R_target=q[i]-q[j],T_base=0.,T_target=float(r.token_bf),
            masks=len(q),length=r.length,maxp=r.bmax,order=r.order)
        for k in 'KV':
            for field in ['local','propagated','total']:
                row[k+field]=r[k+'_'+field]
        rows.append(row)
    d=pd.DataFrame(rows)
    assert len(d)==118 and d.uid.nunique()==32 and d.state.nunique()==59
    kernels={}
    for tag in ['signed','abs']:
        all_k=[]
        for ch in 'KV':
            for role in ['total','round','history']:
                a=gram[f'{ch}_{role}_{tag}'].astype(float)
                assert a.shape==(118,118) and np.allclose(a,a.T,atol=1e-5)
                norm=np.sqrt(np.diag(a))
                assert (norm>0).all()
                all_k.append(a/np.outer(norm,norm))
        kernels[tag]=np.mean(all_k,axis=0)
        assert np.linalg.eigvalsh(kernels[tag]).min()>-1e-5
    save(d,'inputs144')
    kernels['norm']=np.zeros_like(kernels['signed'])
    return d,kernels

def data168():
    assert sha(O.parent/'h168_diagnostics/H168_diagnostics88.zip')=='ce4a74e05ee948c85874a4439e6e87ec2e4a2a2700281b75bcb87181dee73ef2'
    a=read173('h168_states')
    p=read173('h168_patches')
    p=p[p.patch.isin(['prefix_keys','prefix_values'])].copy()
    assert len(a)==88 and len(p)==6336
    assert a.groupby('state')[['qm','bm','target','alt']].nunique().max().max()==1
    assert p.groupby(['state','layer','patch']).dm.nunique().max()==1
    save(p,'all168_layers')
    save(a,'all168_anchors')
    p=p.drop_duplicates(['state','layer','patch'])
    assert len(p)==5616
    d=a.drop_duplicates('state').copy().set_index('state')
    d['M_base']=d.qm
    d['M_target']=d.bm
    for ch,name in [('k','prefix_keys'),('v','prefix_values')]:
        u=p[p.patch==name].pivot(index='state',columns='layer',values='dm')
        assert u.shape==(78,36) and not u.isna().any().any()
        d['M_'+ch]=d.qm+u.sum(axis=1)
        d['total_abs_'+ch]=abs(u).sum(axis=1)
    d['fold']=d.uid.map(fold)
    d['tie']=((d.bm==0)|(d.qm==0)).astype(int)
    d=d.reset_index()
    save(d,'inputs168')
    return d

def ridge(X,y,tr,te,w,key,kernel=None):
    mu=X[tr].mean(0)
    sd=np.maximum(X[tr].std(0),1e-8)
    x=np.clip((X-mu)/sd,-6,6)
    xc=w@x[tr]
    x=x-xc
    adj=w@y[tr]
    weights[key+'_mean']=mu
    weights[key+'_sd']=sd
    weights[key+'_center']=xc
    weights[key+'_intercept']=np.array([adj])
    if kernel is None:
        b=x[tr]
        coef=np.linalg.solve((b.T*w)@b+.02*np.eye(x.shape[1]),(b.T*w)@(y[tr]-adj))
        weights[key+'_coef']=coef
        return adj+x[te]@coef
    # Training-fold centering of linear cosine kernels, without target statistics.
    a=kernel[:,tr]
    b=a@w
    k=a-b[:,None]-b[tr][None,:]+w@b[tr]+(x@x[tr].T)/x.shape[1]
    coef=np.linalg.solve(k[tr]+np.diag(.02/w),y[tr]-adj)
    weights[key+'_coef']=coef
    weights[key+'_train']=np.flatnonzero(tr)
    return adj+k[te]@coef

def fit(d,case,metric,kernels=None):
    d=d.reset_index(drop=True)
    b=d[metric+'_base'].to_numpy()
    y=d[metric+'_target'].to_numpy()
    delta=y-b
    models={}
    if case=='144':
        cols=['P_base','masks','length','maxp']+[c+t for c in 'KV' for t in ['local','propagated','total']]
        X=d[cols].to_numpy()
        models={'norm':X,'absolute':X,'signed':X}
    else:
        a=d[metric+'_k'].to_numpy()-b
        v=d[metric+'_v'].to_numpy()-b
        features=np.c_[b,abs(a),abs(v)]
        if case=='168':
            features=np.c_[features,d.total_abs_k,d.total_abs_v]
        models={'absolute':features,'signed':np.c_[features,a,v]}
        if case=='A':
            cols=[k for k in d if k.endswith(('_r','_h'))]
            cos=[k for k in d if k.endswith('_cos')]
            assert len(cols)==8 and len(cos)==4
            mag=np.c_[b,d.masks,np.log1p(100*d[cols].to_numpy())]
            models.update(norm=mag,abs_cos=np.c_[mag,abs(d[cos].to_numpy())],
                          signed_cos=np.c_[mag,d[cos].to_numpy()])
    modes=d['mode'].to_numpy()
    for src in 'QK':
        for dst in 'QK':
            target=modes==dst
            out=d.loc[target,['state','uid','fold','tie']].copy()
            out['case']=case
            out['metric']=metric
            out['source']=src
            out['target']=dst
            out['base']=b[target]
            out['truth']=y[target]
            if case!='144':
                out['effect1']=a[target]
                out['effect2']=v[target]
                out['sum']=b[target]+a[target]+v[target]
            if case in ['A','B','age']:
                for k in ['job','origin','depth','domain','observed','native','base_code','base_native']:
                    out[k]=d.loc[target,k]
                if metric=='P':out['vector']=d.loc[target,'vector']
            for f in range(5):
                tr=(d.fold.to_numpy()!=f)&(modes==src)
                te=(d.fold.to_numpy()==f)&target
                if not te.any():continue
                train=d[tr]
                assert len(train)>0 and not set(train.uid)&set(d[te].uid)
                w=1/train.groupby('uid').uid.transform('size').to_numpy()
                w=w/w.sum()
                key=f'{case}_{metric}_{src}_{dst}_{f}'
                splits.append(dict(key=key,ntrain=sum(tr),ntest=sum(te),tasks=train.uid.nunique(),
                    held=d[te].uid.nunique(),overlap=0))
                for name,X in models.items():
                    kernel=None if kernels is None else kernels.get('abs' if name=='absolute' else name)
                    hat=b[te]+ridge(X,delta,tr,te,w,key+'_'+name,kernel)
                    if case=='144' and metric=='T':hat=hat.clip(0,1)
                    out.loc[d.index[te],name]=hat
            assert np.isfinite(out[list(models)].to_numpy()).all()
            predictions.append(out)
def main():
    d,k=data144()
    for m in 'PRT':fit(d,'144',m,k)
    print('H144',len(d),d.uid.nunique())
    u=data168()
    fit(u,'168','M')
    print('H168',len(u),u.uid.nunique())
    data=pd.read_csv(O/'inputs180.csv.gz')
    assert (data.fold==data.uid.map(fold)).all()
    for case,d in data.groupby('case'):
        for m in 'PTRY':fit(d,case,m)
        print(case,len(d),d.uid.nunique())
    df=pd.concat(predictions,ignore_index=True)
    save(df,'predictions')
    pd.DataFrame(splits).to_csv(O/'splits.csv',index=False)
    np.savez_compressed(O/'models.npz',**weights)
    print('predictions',len(df),'splits',len(splits))
if __name__=='__main__':main()

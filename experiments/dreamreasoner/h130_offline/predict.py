"""Reconstruct the linear score for a held-out pair (or use linear() for new inputs)."""
from learn import D,inputs,make,auxdesign,auxiliary_features
import numpy as np,pandas as pd,sys
def linear(model,idx,x):
    """Primal weights from the archived dual ridge, x in original H129 row order."""
    sl=slice(*model['offsets'][idx:idx+2])
    return x[model['train'][sl]].T@model['weights'][:,sl].T
def demo(row,plan,level,seed):
    t,v,n,dr,sim=inputs()
    k=dict(np.load(D/(plan+'.npz'),allow_pickle=False))
    j=list(k['seeds']).index(seed)
    f=k['fold'][j,row]
    meta=pd.read_csv(D/'fits.csv')
    actual=k['seeds'][0] if level=='full' and not plan.startswith('repeat_') else seed
    use=meta[(meta.plan==plan)&(meta.seed==actual)&(meta.fold==f)&(meta.level==level)]
    assert len(use)
    features=make(t,v,n,dr,sim)
    for r in use.itertuples():
        i=r.index
        if plan=='single':
            z=[auxdesign(auxiliary_features(t,n,dr,sim,u)[[row]],*k['scales'][i]) for u in [0,1]]
            score=(z[0]-z[1])@k['weights'][i]
        else:
            score=[]
            for h,name in enumerate(k['models']):
                x=features[name].astype('f').astype(float)
                w=linear(k,i,x)[:,h]
                score.append(float(x[row]@w))
        rt=int(r.source not in [t['mode'][row],'both'])
        assert np.allclose(score,k['scores'][j,list(k['levels']).index(level),rt,row],atol=1.e-10,rtol=0)
        print('source',r.source,'target',t['mode'][row],dict(zip(k['models'].tolist(),np.asarray(score).tolist())))
if __name__=='__main__':
    demo(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'top2',sys.argv[3] if len(sys.argv)>3 else 'full',int(sys.argv[4]) if len(sys.argv)>4 else 13001)

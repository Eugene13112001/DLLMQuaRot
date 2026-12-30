"""Read all 4096 coordinates for each of layers 8, 17, 26, 35, in that order.
Use float arrays (N,4,4096) or uint16 containing the raw BF16 bits. Supply pre-choice
metadata in the schema used by fit.scalars. Scores are not calibrated probabilities.
Running the file without arguments replays the packaged paired examples.
"""
from fit import M,O,scalars,np,pd
def normalize(x):
    x=np.asarray(x)
    assert x.ndim==3 and x.shape[1:]==(4,4096)
    if x.dtype==np.uint16:x=(x.astype('uint32')<<16).view('float32')
    x=x.astype('f')
    norm=np.linalg.norm(x,axis=2,keepdims=True)
    assert np.isfinite(norm).all() and (norm>0).all()
    return (x/norm).reshape(len(x),-1)
def predict(frame,now,other=None,group='leader',method='full',train='joint',held=5):
    with np.load(M/f'{group}_{method}.npz',allow_pickle=False) as m:
        ix=np.flatnonzero((m['held']==held)&(m['train']==train)).item()
        w=m['weight'][:,ix];b=m['intercept'][ix]
    a=normalize(now)*.5
    assert len(frame)==len(a)
    if method=='kernel':
        alt=normalize(other)*.5
        with np.load(M/'supports.npz',allow_pickle=False) as m:
            ka=normalize(m['answer'])*.5
            kb=normalize(m['alternative'])*.5
        return np.exp((a@ka.T+alt@kb.T).astype(float)-2)@w+b
    if method=='raw':return a@w+b
    h=scalars(frame)
    if method=='history':x=h
    elif method=='full':x=np.column_stack([h,a])
    elif method.startswith('L'):
        lo=[8,17,26,35].index(int(method[1:]))*4096
        x=np.column_stack([h,2*a[:,lo:lo+4096]])
    else:
        alt=normalize(other)*.5
        if method=='time':x=np.column_stack([h,a,a-alt])
        elif method=='pair':x=np.column_stack([h,a,alt])
        elif method=='contrast':x=np.column_stack([h,a-alt])
        else:raise ValueError(method)
    return x@w+b
if __name__=='__main__':
    f=pd.read_csv(O/'answer.csv.gz')
    t=pd.read_csv(O/'answer_detail.csv')
    with np.load(M/'supports.npz',allow_pickle=False) as s:a,b=s['answer'],s['alternative']
    checks=0
    for fold in range(5):
        d=t[(t.route=='joint')&(t.fold==fold)]
        j=d['sample'].to_numpy()
        for method in ('pair','contrast','kernel','risk'):
            args=('leader','full') if method=='risk' else ('answer',method)
            score=predict(f.iloc[j],a[j],b[j],*args,held=fold)
            assert np.allclose(score,d[method],atol=5.e-5)
            checks+=len(j)
    print('Replayed packaged examples:',checks)

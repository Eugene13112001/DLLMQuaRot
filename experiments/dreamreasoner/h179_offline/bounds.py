"""0 impossible, 1 unidentified, 2 attainable in the independent oscillation box."""
from common import *
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'h174_joint_risk'))
import novelty_check as nv
grid=np.array([.01,.03,.1,.3,1.])
def limits(s,e,b=None):
    # Top1 or top2 known. Maximize capped tail sum by spreading, minimize by packing.
    t=s*np.exp(-e)
    cap=s if b is None else b
    fixed=t if b is None else t+np.minimum(b,t)
    tail=np.maximum(0,1-s if b is None else 1-s-b)
    f=np.floor(tail/cap)
    return t/(fixed+tail),t/(fixed+f*np.minimum(cap,t)+np.minimum(t,np.maximum(0,tail-f*cap)))
def bands(s,r,e,p=None):
    u=expit(logit(r)+e)
    if p is None:
        lo,hi=limits(s,e)
        b=np.minimum(s,1-s)
        rl=expit(logit(r)-e); rh=rl
    else:
        b=p[:,0,1]
        z=p[:,:,0]>0
        q=np.where(z,p[:,:,0],.6);v=np.where(z,p[:,:,1],.2)
        assert np.all(v>0)
        low,high=limits(q,e,v)
        lo=low[:,0];hi=high[:,0]
        rl=np.where(z,low,0)[:,1:].max(1);rh=np.where(z,high,0)[:,1:].max(1)
    assert (lo<=hi+1e-10).all()
    flip=s*np.exp(-e)<b
    ub=expit(logit(b)+e)
    pos=(u>lo).astype(np.int8)+(u>hi)
    tok=(flip&(ub>rl)).astype(np.int8)
    both=flip*(pos>0).astype(np.int8)
    if p is not None:
        tok+=flip&(ub>rh)
        both+=flip&(pos==2)
    return np.stack([np.full_like(pos,2),pos,tok,both],1)
def sanity(a):
    rows=[];rng=np.random.default_rng(17904)
    for (mode,y),h in a[a.primary&(a.r>.26)].groupby(['mode','Y']):
        for j in rng.choice(h.index,size=6,replace=False):
            s,r=a.loc[j,['s','r']]
            for c in range(2):
                size=5
                def completion(s):
                    other=(1-s)/(size-1)
                    b=other if c==0 else .9*min(1-s,s)+.1*other
                    return [s,b]+[(1-s-b)/(size-2)]*(size-2)
                p=np.array([completion(s),completion(r)])
                assert np.allclose(p.sum(1),1) and np.all(p[:,0]>p[:,1])
                e=rng.choice(grid)
                exact=nv.outcomes(p,np.array([e,e]))
                for n,i in enumerate([None,p[None,:,:2]]):
                    band=bands(np.array([s]),np.array([r]),e,i)[0]
                    assert all(pred==1 or (pred==2)==truth for pred,truth in zip(band,exact))
                for k,closed in enumerate(exact):
                    lp=nv.feasible(p,np.array([e,e]),k//2,k%2)
                    rows.append(dict(index=j,mode=mode,observed=y,completion=c,s=s,r=r,b=p[0,1],b2=p[1,1],
                        epsilon=e,outcome=k,formula=int(closed),lp=int(lp)))
                    assert lp==closed
    save(rows,'lp')
    print('LP',len(rows))
if __name__=='__main__':
    a=pd.read_csv(O/'panel.csv.gz',usecols='index src uid mode strict primary Y bmax bg'.split(),float_precision='round_trip')
    a=a[a.strict].copy()
    a['s']=a.bmax;a['r']=a.s*np.exp(-a.bg)
    b=read('eligible_gz')
    p=np.load(O/'reverse_top2.npz')['p']
    b['s']=p[:,0,0];b['r']=p[:,1,0];b['Y']=2*b.token_at_q+b.P
    b=b[b.s>p[:,0,1]].copy()
    p=p[b.index]
    res=[];dump=dict(grid=grid)
    for label,d,arr in [('BF',a,None),('K4',b,p)]:
        s=d.s.to_numpy();r=d.r.to_numpy()
        assert np.all((s>r)&(r>0)&(s<1))
        codes=np.stack([bands(s,r,e,arr) for e in grid])
        assert (np.diff(codes,axis=0)>=0).all()
        dump[label+'_index']=d.index.values;dump[label]=codes
        old=np.log(s/r)*.5
        new=(logit(s)-logit(r))*.5
        dump[label+'_old']=old;dump[label+'_odds']=new
        assert np.all(new>=old-1e-12)
        groups=list(d.groupby(['src','mode']).indices.items())
        take=d.primary.values if label=='BF' else np.ones(len(d),bool)
        for m in modes:
            ix=np.flatnonzero(take&(d['mode'].values==m))
            groups.append((('main',m),ix))
        Y=d.Y.to_numpy()
        for (src,m),ix in groups:
            for j,e in enumerate(grid):
                for k in range(4):
                    code=codes[j,ix,k];obs=Y[ix]==k
                    res.append(dict(reference=label,scope=src,mode=m,e=e,Y=k,n=len(ix),
                        excluded=sum(code==0),unknown=sum(code==1),attainable=sum(code==2),
                        observed=sum(obs),outside=sum(obs&(code==0)),old_pos=sum(old[ix]>=e),odds_pos=sum(new[ix]>=e)))
        print(label,len(s),flush=True)
    save(res,'bounds')
    np.savez_compressed(O/'bands.npz',**dump)
    sanity(a)

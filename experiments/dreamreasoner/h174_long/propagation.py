"""Synthetic block/layer response demonstration. No DreamReasoner data."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax

def simulate(blocks=18, layers=5, width=3, seed=17501):
    rng=np.random.default_rng(seed)
    # First index is the reading block, second the origin of a pair of rows.
    base=rng.normal(size=(blocks,layers,2,width))*.35
    queries=rng.normal(size=(blocks,layers,width))
    mix=rng.normal(size=(layers,width,2*width))*.22
    offsets=rng.normal(size=base.shape)*.04
    eps=np.zeros((blocks,)+base.shape)
    for t in range(1,blocks):
        eps[t,:t]=offsets[:t]+.15*rng.normal(size=base[:t].shape)*.04

    def run(errors, linear=False):
        rows=np.zeros_like(base)
        for t in range(1,blocks):
            for l in range(1,layers):
                k,v=base[:t,l-1].transpose(1,0,2)
                dk,dv=(rows[:t,l-1]+errors[t,:t,l-1]).transpose(1,0,2)
                q=queries[t,l-1]/np.sqrt(width)
                w=softmax(k@q)
                if linear:
                    diff=w@dv+(w*(dk@q))@(v-w@v)
                else:
                    diff=softmax((k+dk)@q)@(v+dv)-w@v
                rows[t,l]=(diff@mix[l]).reshape(2,width)
        return rows
    approx=run(eps,True)
    residual=[]
    for alpha in (1.,.5,.25,.125):
        err=np.linalg.norm(run(alpha*eps)-alpha*approx)
        residual.append(float(err))
    assert np.allclose(np.array(residual[:-1])/residual[1:],4,rtol=.1)
    # Replacing one read of the source affects later rows even with IDs locked.
    once=np.zeros_like(eps)
    once[2,0]=eps[2,0]
    history=run(once,True)
    assert np.linalg.norm(history[3:])>0 and not history[3:,:2].any()
    # First-order effects of all sources sum to the joint response.
    parts=[]
    for r in range(blocks-1):
        err=np.zeros_like(eps)
        err[:,r]=eps[:,r]
        parts.append(run(err,True))
    add=float(np.max(abs(np.sum(parts,axis=0)-approx)))
    assert add<1e-12
    return dict(seed=seed,blocks=blocks,layers=layers,scales=[1,.5,.25,.125],
                first_order_remainder=residual,superposition_max_error=add,
                inherited_after_removing_single_read=float(np.linalg.norm(history[3:])),
                note='Synthetic attention stack only. No fitted model and no GPU.')
if __name__=='__main__':
    d=Path('out/h174_long')
    d.mkdir(exist_ok=True,parents=True)
    stats=simulate()
    print(stats)
    (d/'synthetic.json').write_text(json.dumps(stats,indent=2))

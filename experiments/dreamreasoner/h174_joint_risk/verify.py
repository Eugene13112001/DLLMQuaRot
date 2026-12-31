"""Numerical checks on synthetic examples. These do not validate the data model."""
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax, ndtr
from model import boundaries, classify, head_jvp, margin_jvp, gaussian, project

rng = np.random.default_rng(17402)
r = rng.normal
z = r(size=(20000,5,8))*3
p = softmax(z,axis=-1)
i,a = 1,2
m,y = boundaries(z,i,a)
t,g = classify(m,y)
assert np.array_equal(t,p[:,i].argmax(1)!=a)
assert np.array_equal(g,p.max(2).argmax(1)!=i)
assert np.array_equal(t | g,t | (y<0))
assert np.array_equal((y<0) & ~g,(m<y) & (y<0))
hi = p.max(2)>.90
keep = (~g & ~t & (hi.sum(1)<=1))
assert np.array_equal(keep,(m>0)&(y>0)&(np.delete(p,i,axis=1).max((1,2))<=.90))
assert np.array_equal(hi[:,i] | (~hi.any(1) & ~g),hi[:,i] | ~g)
q,k,v,dk,dv,w = [r(size=s) for s in [(3,4),(7,4),(7,4),(7,4),(7,4),(4,9)]]
dk[-3:] = dv[-3:] = 0.
def forward(x,y):
    return (softmax(q@(k+x*dk).T/2,axis=-1)@(v+y*dv)) @ w
z0 = forward(0,0)
p = softmax(z0,axis=1)
i,a = np.unravel_index(p.argmax(),p.shape)
b = z0[i].argsort()[-2]
p[i,:] = 0
j,vj = np.unravel_index(p.argmax(),p.shape)
kout,vout = head_jvp(q,k,v,dk,dv)
weights = softmax(q@k.T/2,axis=1)
shift = softmax(q@(k+dk).T/2,axis=1) - weights
np.testing.assert_allclose(forward(1,1)-z0,(shift@v+weights@dv+shift@dv)@w)
np.testing.assert_allclose(forward(1,1)-forward(1,0)-forward(0,1)+z0,(shift@dv)@w)
errors = []
for x,y in [(1,0),(0,1),(1,1)]:
    dz = (x*kout+y*vout)@w
    pred = margin_jvp(z0,dz,i,a,b,j,vj)
    h = 1e-5
    def val(h):
        return np.array(boundaries(forward(h*x,h*y),i,a))
    errors.append(float(np.max(abs(pred-(val(h)-val(-h))/(2*h)))))
assert max(errors)<1e-7
cases = []
for rho in [-.95,-.5,0,.4,.95]:
    mean = [.12,.02]
    cov = [[.25,.1*rho],[.1*rho,.04]]
    probs = gaussian(mean,cov)
    m,y = rng.multivariate_normal(mean,cov,400000).T
    t,g = classify(m,y)
    empirical = np.bincount(t.astype(int)+2*g,minlength=4)/len(t)
    err = float(abs(probs-empirical).max())
    assert err < .004
    if not rho:
        assert abs(probs[0]-ndtr(.12/.5)*ndtr(.02/.2)) < 1e-10
    cases.append(dict(rho=rho,p=probs.tolist(),observed=empirical.tolist(),max_abs_error=err))
ek = r(size=(250,6))
ev = .7*ek+r(size=ek.shape)
hk,hv = r(size=(2,2,6))
mean,cov,cross = project([.1,.2],hk,hv,(ek,ev))
ref = ek@hk.T + ev@hv.T + [.1,.2]
np.testing.assert_allclose(mean,ref.mean(0))
np.testing.assert_allclose(cov,np.cov(ref.T))
assert np.linalg.norm(cross)>0
info = dict(seed=17402,logits=20000,finite_difference_errors=errors,projection_verified=True,
            draws_per_case=400000,gaussian_tests=cases)
Path('out/h174_joint_risk').mkdir(exist_ok=True,parents=True)
Path('out/h174_joint_risk/tests.json').write_text(json.dumps(info,indent=2))
print('OK',max(errors),max(c['max_abs_error'] for c in cases))

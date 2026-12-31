"""One-step BF-to-quantized diagnostic. Natural logs. Positions in mask only."""
import numpy as np
from scipy.special import log_softmax, ndtr
from scipy.integrate import quad


def boundaries(z, i, a):
    """Last two axes are masked positions and vocabulary. No ties."""
    p = log_softmax(z, axis=-1)
    A = p[..., i, a].copy()
    p[..., i, a] = -np.inf
    B = p[..., i, :].max(-1)
    p[..., i, :] = -np.inf
    C = p.max((-1,-2))
    return A-B, A-C


def classify(m,y):
    # Strict inequalities, ties must be filtered separately.
    return m < 0, y + np.maximum(-m,0) < 0


def head_jvp(q,k,v,dk,dv):
    """All attended keys incl. current block. Use zero perturbation on unchanged rows."""
    scale = q.shape[-1]**-.5
    w = np.exp(log_softmax(q @ k.T * scale, axis=-1))
    ds = q @ dk.T * scale
    return (w * (ds - (w*ds).sum(-1, keepdims=True))) @ v, w @ dv


def margin_jvp(z,dz,i,a,b,j,v):
    """At fixed competitors b and (j,v). dz must include all downstream paths."""
    p = np.exp(log_softmax(z,axis=-1))
    dl = dz - (p*dz).sum(-1,keepdims=True)
    return np.array([dz[i,a]-dz[i,b],dl[i,a]-dl[j,v]])


def project(base,hk,hv,errors):
    """Paired calibration draws at a given geometry. Avoid a dense KV covariance."""
    k,v = errors
    x = k @ hk.T
    y = v @ hv.T
    if x.shape != y.shape or len(x) < 2:
        raise ValueError('Need aligned K,V draws')
    s = np.cov(np.column_stack([x,y]),rowvar=False)
    direct = s[:2,:2]+s[2:,2:]
    cross = s[:2,2:]+s[2:,:2]
    return np.asarray(base)+(x+y).mean(0), direct+cross, cross


def phi2(a,b,r):
    """Standard bivariate normal CDF via conditional integration."""
    if abs(r)>=1:
        raise ValueError('singular pair')
    # Truncate far tails below double-precision absolute tolerance.
    if min(a,b)<-12:
        return 0.
    if a>12:
        return float(ndtr(b))
    if b>12:
        return float(ndtr(a))
    s = np.sqrt((1-r)*(1+r))
    t = b/r if abs(r)>1e-12 else 0
    return quad(lambda x: np.exp(-x*x/2)*ndtr((b-r*x)/s)/np.sqrt(2*np.pi),
                -12,a,epsabs=1e-12,epsrel=1e-11,points=[t] if -12<t<a else None)[0]


def gaussian(mean,cov):
    """Order of cells [neither, token only, position only, both]."""
    m,y = map(float,mean)
    cov = np.asarray(cov,dtype=float)
    if cov.shape!=(2,2) or not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min()<=0:
        raise ValueError('Need positive definite symmetric 2x2 covariance')
    u,c = cov[0]
    v = cov[1,1]
    sm,sy,sd = np.sqrt([u,v,u+v-2*c])
    p00 = phi2(m/sm,y/sy,c/(sm*sy))
    p11 = phi2(-m/sm,(m-y)/sd,(c-u)/(sm*sd))
    p = np.array([p00,ndtr(-m/sm)-p11,ndtr(m/sm)-p00,p11])
    if p.min() < -1e-9:
        raise ArithmeticError('integration failure')
    return np.maximum(p,0)/np.maximum(p,0).sum()

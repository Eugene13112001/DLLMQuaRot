"""Score a candidate pair before unmasking. Pipe one JSON record per line to stdin."""
import numpy as np,sys,json,argparse
from scipy.special import expit
from prepare import D,initial
def score(mask,cols,params):
 h,t,p=[mask[k] for k in ('positions','tokens','probs')]
 a,b=mask['a'],mask['b']
 if not (a!=b and a in h and b in h and len(h)==len(set(h))==len(t)==len(p) and all(0<=i<32 for i in h) and all(0<=s<=1 for s in p)):
  raise ValueError('Invalid mask or candidates')
 row=initial([h,t,p],a,b)
 x=np.array([row[k] for k in cols[:26]])
 out={}
 for target,(c,s,w) in params.items():
  z=np.clip((x-c)/s,-5,5)
  out[target]=0.0 if len(h)==2 and target!='final' else float(expit(z@w[:-1]+w[-1]))
 return out
if __name__=='__main__':
 opts=argparse.ArgumentParser()
 opts.add_argument('--source',choices=['both','Q','K'],default='both')
 args=opts.parse_args()
 cols=json.loads((D/'runtime.json').read_text())['features']
 with np.load(D/'models.npz',allow_pickle=False) as z:
  params={k:[z[f's14201_-1_{args.source}_{k}_all_{j}'] for j in ('c','s','C')] for k in ['merge','early','final','durable']}
 for line in sys.stdin:
  if line.strip():print(json.dumps(score(json.loads(line),cols,params)))

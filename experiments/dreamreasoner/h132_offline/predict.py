"""Display saved out-of-task H132 scores for a logged row. Positive means prefer b by local loss."""
from fit import *
import sys
def predict(row=0):
    t,raw=load()
    assert 0<=row<len(t)
    z=t.iloc[[row]]
    print(z[['row','uid','mode','A','B']].to_string(index=False))
    for src in sources:
        ft=features(z,raw[[row]],src)
        with np.load(D/'models'/f'all_0_{src}_{t.fold[row]}.npz') as u:
            assert row in u['test'] and z.uid.iloc[0] not in t.uid.iloc[u['train']].values
            print(src,{k:round((x@u[k]).item(),6) for k,x in ft.items()})
if __name__=='__main__': predict(int(sys.argv[1]) if len(sys.argv)>1 else 0)

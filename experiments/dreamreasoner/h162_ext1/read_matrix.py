"""Read all 36 layers or stream selected layers, with no GPU."""
import sys,gzip
from pathlib import Path
import numpy as np
def layers(path):
    with gzip.open(path,'rb') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,typ=np.lib.format.read_array_header_1_0(f)
        assert typ==np.dtype('<u2') and not order and shape[:3]==(36,32,32)
        for i in range(shape[0]):
            block=np.frombuffer(f.read(2*int(np.prod(shape[1:]))),dtype='<u2').reshape(shape[1:])
            yield i,(block.astype('<u4')<<16).view('<f4')
        assert f.read(1)==b''
if __name__=='__main__':
    for i,x in layers(Path(sys.argv[1])):
        err=float(abs(x.sum(-1)-1).max())
        assert err<.005 and np.isfinite(x).all()
        print(i,x.shape,err)

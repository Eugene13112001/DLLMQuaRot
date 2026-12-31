"""Small CPU fixture for the actual bundled measurement grid and logit bounds."""
from pathlib import Path
import tempfile,sys,zipfile,types,json,csv
import torch
from types import SimpleNamespace as NS
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(Path.home()/'Downloads/H180_AB_ext1.pyz') as z:
        for f in ('measure.py','worker.py','input/AB_grid.csv','input/protocol.json'):z.extract(f,td)
    sys.path.insert(0,td)
    import measure as m
    eps=json.loads((Path(td)/'input/protocol.json').read_text())['thresholds']
    grid=list(csv.reader((Path(td)/'input/AB_grid.csv').read_text().splitlines()))[1:]
    def cache(v):
        return NS(layers=[NS(keys=torch.full((1,1,64,3),v),values=torch.full((1,1,64,3),v+10))])
    c={k:cache(float(i)) for i,k in enumerate('XYZ')}
    for _,old,last in grid:
        s=m.splice(c,old,last).layers[0]
        for j,k in enumerate(['keys','values']):
            for pos,segment in [(0,old),(-1,last)]:
                assert torch.equal(getattr(s,k)[:,:,pos],getattr(c[segment[j]].layers[0],k)[:,:,pos])
    assert m.errors(c)[0][0][0][3]==96
    def output(z):
        p,t=z.softmax(-1).max(-1)
        return z,torch.ones(1,2,len(z),4),t.tolist(),p.tolist()
    torch.manual_seed(180)
    seen=set()
    for _ in range(250):
        z=torch.randn(8,137)
        ref=output(z)
        r=m.compare(ref,output(z+torch.randn_like(z)),list(range(8)),eps)
        seen.add(r['fp32_tp'])
        assert not r['measured_violation']
        json.dumps(r,allow_nan=False)
    assert seen==set(range(4))
    print('CPU fixture passed. 19 cache mixes, 250 logit pairs covering all four outcomes.')

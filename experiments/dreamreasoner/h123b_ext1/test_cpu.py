"""CPU-only validation using local H115 and H94 archives. Never loads model code."""
import csv, hashlib, io, json, os, sys, tempfile, types, zipfile
from pathlib import Path

def load(d):
    body = Path(__file__).with_name('launch.sh').read_text(encoding='utf-8')
    for f, key in [('plan.json','PLAN123'),('worker.py','PY123'),('queue.sh','SH123')]:
        data = body.split("<<'"+key+"'\n",1)[1].split('\n'+key+'\n',1)[0].encode()+b'\n'
        assert hashlib.sha256(data).hexdigest()+'  '+f+'\n' in body
        (d/f).write_bytes(data)
    m = types.ModuleType('worker')
    m.__file__ = str(d/'worker.py')
    exec(compile((d/'worker.py').read_bytes(),m.__file__,'exec'),vars(m))
    m.guard = lambda: None
    m.R.mkdir()
    return m

def fail(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('Expected validation failure')

def parent(m,d):
    f = d/'h123a.zip'
    with zipfile.ZipFile(f,'w') as z:
        z.writestr('protocol.json','{"version":"H123A"}')
        for i in range(148):
            z.writestr(f'results/{i}/DONE',b'')
    (d/'FINISHED').write_text('0'*64+'  h123a.zip\n')
    fail(lambda:m.verify_A(d))
    (d/'FINISHED').write_text(m.digest(f)+'  h123a.zip\n')
    m.verify_A(d)

def simulate(m):
    j = dict(fid='probe',block=32,step=2,n=1,A=0,B=1,ta=10,tb=11,vb=12,uid='u',quant='K')
    j['state'] = m.sig(['H200','u','K',hashlib.sha256().hexdigest(),32,2,[0,1],[10,11],[.3,.29],[0]])
    old = m.getmeta
    outcomes = {}
    m.getmeta = lambda j,a:outcomes[a]
    for arm in 'ABCE':
        r = m.start(j,arm)
        x = m.commit(r,32,2,[0],[0,1],[10,11],[.3,.29])
        k = 1 if arm in 'AE' else 0
        assert x['chosen']==[1-k] and x['written']==[11-k]
        y = m.commit(r,32,3,[k],[k],[12],[.8])
        assert y['written']==[dict(A=12,B=12,C=10,E=11)[arm]]
        outcomes[arm] = r['lock']
    fail(lambda:m.commit(m.start(j,'B'),32,2,[0],[0,1],[10,11],[.31,.29]))
    m.getmeta = old

if __name__=='__main__':
    assert __debug__
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        m=load(d)
        parent(m,d)
        simulate(m)
        if len(sys.argv)>1:
            root=Path(sys.argv[1])
            jobs=m.setup(root/'h94.zip')
            m.native(jobs,root/'h115_full.zip')
            done=m.resume(jobs)
            assert len(done)==294 and done==m.resume(jobs)
            assert sum(v['arm']=='E' for v in done.values())==102
            for j in jobs:
                a=m.target(j,'A')
                r=m.start(j,'A')
                for b,s,q,c,h,t,p,w in m.rows((a/'trace.jsonl.gz').read_bytes()):
                    v=m.commit(r,b,s,q,h,t,p)
                    assert (c,w)==(v['chosen'],v['written'])
                    if 'lock' in r:
                        assert all(done[j['fid'],'A'][k]==v for k,v in r['lock'].items())
                        break
                assert 'lock' in r
            (m.target(jobs[0],'A')/'DONE').write_text('bad')
            fail(lambda:m.resume(jobs))
            print('Verified 192 forks and 102 identical E continuations')
        print('CPU OK')

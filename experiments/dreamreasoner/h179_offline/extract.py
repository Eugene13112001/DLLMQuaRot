from common import *
import sys,orjson
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
a=read('eligible_gz')
want={(r.key,r.n):i for i,r in enumerate(a.itertuples())}
assert len(want)==len(a)
p=np.zeros((len(a),32,2))
for k,raw in v.rawstream(set(a.key)):
    for n,z in enumerate(v.lines(raw),1):
        i=want.pop((k,n),None)
        if i is None:continue
        row=a.iloc[i]
        h=z['hidden'];b=h.index(row.bfpos);q=h.index(row.qpos)
        t=np.array(z['top2_probs'])
        assert t[b,0]==row.q_first and t[b,1]==row.q_second and t[:,0].argmax()==q
        assert t[:,0].max()==max(row.q_first,row.other) and len(h)==row['count']
        assert row.token_at_q==int(z['tokens'][q]!=z['bf_tokens'][q])
        p[i,:len(h)]=t[np.argsort(-t[:,0])]
assert not want
print('zero runner, ties, max rounding',sum(p[:,0,1]==0),sum(p[:,0,0]==p[:,0,1]),(p.sum(2)-1).max())
assert np.all(p[:,:,0]>=p[:,:,1]) and (p.sum(2)-1).max()<2e-6
np.savez_compressed(O/'reverse_top2.npz',p=p)

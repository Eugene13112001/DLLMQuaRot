"""Within-task depth and rank diagnostics. H35 only. Retain the same position in both arms."""
from pathlib import Path
import numpy as np,pandas as pd,orjson as js,gzip,hashlib
O=Path('out/h170_offline')
root=next((Path.home()/'Downloads').glob('dream_h35_bf*'))
from collections import defaultdict
rows=[];detail=[]
for idx,r in enumerate(pd.read_csv('out/h169_offline/coverage.csv').query("src=='H35'").itertuples()):
    raw=(root/(r.key+'.jsonl.gz')).read_bytes();assert hashlib.sha256(raw).hexdigest()==r.sha
    t=list(map(js.loads,gzip.decompress(raw).splitlines()))
    H=np.array([len(z['hidden']) for z in t]);b=np.repeat([z['block'] for z in t],H)
    q,y,qt,bt=[np.concatenate([z[k] for z in t]) for k in ('probs','bf_probs','tokens','bf_tokens')]
    assert len(q)==r.slots and (q>.9).sum()==r.q90 and (y>.9).sum()==r.bf90
    att=np.repeat([z['step']==1 for z in t],H)
    same=qt==bt
    def odds(a):return np.log(a/(1-a))
    # No saturation correction. Compare within the symmetric non-saturated interval.
    elig=(np.minimum(q,y)>.01)&(np.maximum(q,y)<.99)&same
    gap=np.zeros(len(q));gap[elig]=odds(q[elig])-odds(y[elig])
    key=dict(key=r.key,uid=r.uid,mode=r.mode)
    for l,h in [(0,256),(256,512),(512,1024),(1024,2048),(2048,4096),(4096,8192),(8192,16384),(16384,24576),(0,24576)]:
        mask=(b>=l)&(b<h)
        if not mask.any():continue
        row=dict(**key,lo=l,hi=h,complete=int(b.max()+32>=h))
        for name,c in [('all',mask),('same',mask&same),('first',mask&att),('late',mask&~att),('interior',mask&elig)]:
            if c.any():
                row.update({name+'_n':int(c.sum()),name+'_conf':(q[c]-y[c]).mean(),name+'_shift':((q[c]>.9).sum()-(y[c]>.9).sum())/c.sum(),name+'_abs':abs(q[c]-y[c]).mean()})
        for name,a in [('medium',(q+y>=.5)&(q+y<1.5)),('high',(q+y>=1.5)),('low',(q+y<.5))]:
            c=mask&elig&a
            if c.any():row[name+'_odds']=gap[c].mean()
        rows.append(row)
    for z in t:
        if not z['gate']:continue
        u,w=z['probs'],z['bf_probs'];a=z['hidden'].index(z['q'][0])
        f=z['hidden'].index(z['bf_top'])
        detail.append(dict(**key,block=z['block'],step=z['step'],qmax=max(u),bmax=max(w),max_drop=max(w)-max(u),
          tie=int(z['tie']),qgap=max(u)-sorted(u)[-2],bgap=max(w)-sorted(w)[-2],same_tokens=int(z['tokens']==z['bf_tokens']),
          diff=int(f!=a),at_q=w[a]-u[a],at_b=w[f]-u[f],loss=w[f]-w[a],swap=int(z['swap']),
          fixed=int(z['category']=='fixed'),spoiled=int(z['category']=='spoiled'),category=z['category']))
    if idx%50==0:print(idx,flush=True)
for name,data in [('depth',rows),('gate_margins',detail)]:
    pd.DataFrame(data).to_csv(O/(name+'.csv.gz'),float_format='%.12g',index=False,compression={'method':'gzip','mtime':0})
print(len(rows),len(detail))

"""Separate positional mismatch from token sequence changes. No embedding or grader."""
from common import *
import re
d=pd.read_csv(D/'events.csv')
tokens=js.loads((D/'tokens.json').read_bytes())
def lcs(a,b):
    arr=[0]*(len(b)+1)
    for x in a:
        prev=arr;arr=[0]
        for j,y in enumerate(b):
            arr.append(prev[j]+1 if x==y else max(arr[-1],prev[j+1]))
    return arr[-1]
def feats(x,y):
    norm=lambda z:re.sub(r'\s+','',z)
    digits=lambda z:re.findall(r'\d+',z)
    ops=lambda z:re.findall(r'[=<>±+−*/%×^÷≤≥≠\-]|\\(?:frac|sqrt|sum|prod|cdot|times|leq|geq)\b',z)
    return dict(number_change=int(digits(x)!=digits(y)),operator_change=int(ops(x)!=ops(y)),same_compact=int(norm(x)==norm(y)),has_num=int(bool(digits(x) or digits(y))))
blocks=js.loads((D/'block_text.json').read_bytes())
def dec(seq):return blocks[','.join(map(str,seq))]
rows=[]
for r,z in zip(d.itertuples(),map(js.loads,gzip.open(D/'snapshot.jsonl.gz')),strict=True):
    assert z['state']==r.state
    off=r.bl-max(0,r.bl-32)
    xx,yy=z['x'][off:off+32],z['y'][off:off+32]
    o=sorted(set(z['L'][0][0])-{r.A,r.B})
    a=[xx[i] for i in o];b=[yy[i] for i in o]
    n=len(o);same=sum(i==j for i,j in zip(a,b))
    assert n-same==r.third_n
    common=lcs(a,b);assert same<=common<=n
    rows.append(dict(row=r.row,lcs_other=common,nonaligned=(n-common)/n if n else np.nan,realigned=(common-same)/n if n else np.nan,
                     lcs_block=lcs(xx,yy),**feats(dec(xx),dec(yy))))
save(rows,'alignment.csv')
d=d.merge(pd.DataFrame(rows),on='row',validate='1:1')
d['branch']=np.where(d.bf_first==d.B,'B',np.where(d.bf_first==d.A,'A','third'))
out=[]
for mode in ['both','Q','K']:
    for kind in ['All','Pure','Mixed']:
        g=d[((d['mode']==mode)|(mode=='both'))&((d.kind==kind)|(kind=='All'))]
        for key,z in [('all',g),('BF_topB',g[g.branch=='B']),('BF_topA',g[g.branch=='A']),('BF_other',g[g.branch=='third']),
                      ('no_later_128',g[g.no_followup]),('same_block',g[g.local==0]),('single_old',g[g.single_old==1])]:
            for val,h in [('all',z),*list(z.groupby('response'))]:
                if not len(h):continue
                out.append(dict(mode=mode,kind=kind,slice=key,response=val,n=len(h),tasks=h.uid.nunique(),
                    other_n=h.other.gt(0).sum(),raw=h.third_rate.mean(),residual=h.nonaligned.mean(),recovered=h.realigned.mean(),
                    mean_lcs=h.lcs_block.mean(),number_change=h.number_change.mean(),operator_change=h.operator_change.mean(),
                    windows=h.persist128.count(),diverge=h.persist128.sum(),graded=h.delta.count(),fixed=h.fixed.sum(),spoiled=h.spoiled.sum()))
save(out,'slices.csv')
print(d.branch.value_counts())
print(d.groupby('response')[['third_rate','nonaligned','realigned','lcs_block','number_change','operator_change']].mean().round(3).to_string())

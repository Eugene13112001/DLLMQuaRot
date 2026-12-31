"""Paired confidence on archived inputs. No model execution."""
import os,sys,hashlib,gzip,zipfile
from pathlib import Path
import orjson as js
import numpy as np,pandas as pd
from collections import defaultdict
R=Path.cwd()/'out';O=R/'h170_offline';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
cv=pd.read_csv(R/'h169_offline/coverage.csv').set_index('key')
cv=cv[cv.paired>0]
allrows=[];segments=[];bins=[];common=[];gate_data=[]
def stats(q,b,d):
    q9=q>.9;b9=b>.9
    return dict(n=len(q),q=q.sum(),b=b.sum(),d=(q-b).sum(),l1=abs(q-b).sum(),q90=q9.sum(),b90=b9.sum(),
       up=(q9&~b9).sum(),down=(b9&~q9).sum(),changed=d.sum(),same_d=((q-b)*(~d)).sum(),
       same_up=(q9&~b9&~d).sum(),same_down=(b9&~q9&~d).sum(),
       **{'net'+str(k):int((q>k/100).sum()-(b>k/100).sum()) for k in (50,70,80,85,90,95,98,99)})
def analyze(k,rec,matched):
    r=cv.loc[k];base=dict(key=k,uid=r.uid,mode=r['mode'],src=r.src)
    assert len(rec)==r.paired,(k,len(rec),r.paired)
    n=np.array([len(z[3]) for z in rec]);start=n.cumsum()-n
    q,b=[np.concatenate([z[i] for z in rec]) for i in [3,4]]
    d=np.concatenate([np.not_equal(z[5],z[6]) for z in rec])
    st=stats(q,b,d)
    assert (st['n'],st['q90'],st['b90'],st['up'],st['down'])==(r.slots,r.q90,r.bf90,r.early90,r.late90),k
    mx=np.maximum.reduceat(q,start);mb=np.maximum.reduceat(b,start)
    qn=np.maximum(1,np.add.reduceat((q>.9).astype(int),start));bn=np.maximum(1,np.add.reduceat((b>.9).astype(int),start))
    gate=np.array([z[7] for z in rec],bool)
    top_diff=np.fromiter((z[4][z[3].index(max(z[3]))]-max(z[4]) for z in rec),float)
    allrows.append(dict(**base,**st,steps=len(rec),forced_q=sum(mx<=.9),forced_b=sum(mb<=.9),
       forced_extra=sum((mx<=.9)&(mb>.9)),forced_lost=sum((mx>.9)&(mb<=.9)),total_q=qn.sum(),total_b=bn.sum(),
       max_q=mx.sum(),max_b=mb.sum(),gates=sum(gate),gated_top_diff=(top_diff[gate]<0).sum(),gate_drop=top_diff[gate].sum()))
    if r.src not in ['H35','H115']:return
    if r.src=='H35':
        indices=np.flatnonzero([z[0] in matched for z in rec])
        if len(indices):
            mask=np.repeat(np.isin(np.arange(len(n)),indices),n)
            common.append(dict(**base,steps=len(indices),**stats(q[mask],b[mask],d[mask])))
    block=np.repeat([z[1] for z in rec],n)
    for name,p in [('before_swap',np.repeat([not z[2] for z in rec],n)),('first1024',(block>=32)&(block<1024)),('after4096',block>=4096),
            ('1024to4095',(block>=1024)&(block<4096)),('first_pass',np.repeat([z[8]==1 for z in rec],n)),('same_token',~d),('gate',np.repeat(gate,n))]:
        if p.any():segments.append(dict(**base,segment=name,**stats(q[p],b[p],d[p])))
    if r.src!='H35':return
    # Symmetric strata. Avoid conditioning solely on the BF16 confidence.
    for ref,pp in [('midpoint',(q+b)/2),('bf',b)]:
        cuts=[0,.25,.5,.75,.85,.9,.95,.99,1.1]
        for lo,hi in zip(cuts,cuts[1:]):
            p=(pp>=lo)&(pp<hi)
            if p.any():bins.append(dict(**base,ref=ref,lo=lo,hi=hi,**stats(q[p],b[p],d[p])))
    for j in np.flatnonzero(gate):
        _,bl,edited,u,w,t,bt,_,step,swap,loc=rec[j]
        a=u.index(max(u));order=sorted(range(len(w)),key=lambda i:(-w[i],i!=a,i))
        h=order[0]
        gate_data.append(dict(**base,bl=bl,step=step,prior=edited,qmax=u[a],bmax=w[h],qgap=u[a]-sorted(u)[-2],
             bgap=w[h]-w[order[1]],loss=w[h]-w[a],diff=int(h!=a),swap=swap,
             local=int(loc),net=int(loc)-int(h==a),value=int(t[a]!=bt[a]),changed=int(t!=bt)))
def read35(k):
    r=cv.loc[k];f=next(v.P.glob('dream_h35_bf*/'+k+'.jsonl.gz'));raw=f.read_bytes();assert v.sha(raw)==r.sha
    prefix=hashlib.sha256(js.dumps([r.uid,v.prompt(k)[2]]));vis={};prev=None;ed=False;rec=[];states={}
    for x in v.lines(raw):
        b=x['block']
        if b!=prev:
            if prev is not None:prefix.update(js.dumps(sorted(vis.items())))
            prev=b;vis={}
        state=prefix.copy();state.update(js.dumps([b,sorted(vis.items()),x['hidden']]))
        sid=state.digest()
        assert sid not in states
        states[sid]=(x['bf_tokens'],x['bf_probs'])
        h=x['hidden'];t=x['tokens'];c=x['chosen']
        rec.append((sid,b,ed,x['probs'],x['bf_probs'],t,x['bf_tokens'],x['gate'],x['step'],int(x['swap']),
            x.get('bf_top') in c if x['gate'] else False))
        ed=ed or x['swap'];vis.update({i:t[h.index(i)] for i in c})
    return rec,states
def collect35():
    for idx,(u,g) in enumerate(cv[cv.src=='H35'].groupby('uid')):
        assert len(g)==2
        k,l=g.index;ra,a=read35(k);rb,b=read35(l)
        match={s for s in a.keys()&b.keys() if a[s]==b[s]}
        analyze(k,ra,match);analyze(l,rb,match)
        if idx%20==0:print('H35',idx,len(common),flush=True)
def write():
    for name,rows in [('traces',allrows),('segments',segments),('bands',bins),('common',common),('gates',gate_data)]:
        pd.DataFrame(rows).to_csv(O/(name+'.csv.gz'),index=False,float_format='%.12g',compression={'method':'gzip','mtime':0})
def other():
    for k,r in cv[cv.src=='H115'].iterrows():
        ev=v.lines(v.checked('traces/'+k[4:]+'.jsonl.gz'))
        rec=[(x['state'],x['block'],False,x['probs'],x['bf_probs'],x['tokens'],x['bf_tokens'],True,x['step']) for x in ev]
        analyze(k,rec,set())
    write()
    for family in ['H64','H84','H82','H104']:
        want=set(cv[cv.src==family].index)
        for k,raw in v.rawstream(want):
            assert cv.at[k,'sha']==v.sha(raw)
            rec=[]
            for x in v.lines(raw):
                if isinstance(x,dict) and not x.get('bf_probs'):continue
                b,s,q,c,h,t,p,w,bt,bp=v.unpack(x)
                if bp and bt and len(bp)==len(bt)==len(h):
                    rec.append((None,b,None,p,bp,t,bt,b>=32 and len(q)==1 and len(h)>1 and max(p)<=.6 and max(p)-sorted(p)[-2]<=.02,s))
            analyze(k,rec,set())
        print(family,len(allrows),flush=True)
    assert len(allrows)==len(cv)
if __name__=='__main__':
    collect35();write();other();write()
    print('done',len(allrows),len(gate_data))

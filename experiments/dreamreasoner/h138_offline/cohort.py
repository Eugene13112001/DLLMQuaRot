"""Identify the original +1 states and a second cohort anchored one step before an observed fork."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,orjson as js,gzip
from collections import defaultdict, Counter
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,low_memory=False)
def lines(k):return map(js.loads,gzip.open(D/(k+'.jsonl.gz')))
def sha(b):return hashlib.sha256(b).hexdigest()
def save(t,k):pd.DataFrame(t).to_csv(D/k,index=False,lineterminator='\n',float_format='%.13g',compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
def features(before,now,x):
    h,t,p,c,w,q=before;g,y,v=now[:3]
    assert set(g)==set(h)-set(c) and x in g and x not in c
    j=h.index(x);k=g.index(x)
    others=[i for i in g if i!=x]
    peer_change=sum(t[h.index(i)]!=y[g.index(i)] for i in others)
    return dict(pos=x,old=t[j],at1=y[k],p0=p[j],p1=v[k],dp=v[k]-p[j],switch=int(t[j]!=y[k]),
        margin=v[k]-max([v[g.index(i)] for i in others],default=0),rank=1+sum(a>v[k] for a in v),
        old_rank=1+sum(a>p[j] for a in p),old_remaining_rank=1+sum(p[h.index(i)]>p[j] for i in others),
        nprev=len(c),masks=len(g),peer_change=peer_change,shock=peer_change/max(1,len(others)),
        sole=int(len(g)==1),adjacent=int(min(abs(x-i) for i in c)==1),left=int(max(c)<x),
        same=int(t[j] in w),distance=min(abs(x-i) for i in c),rise=int(v[k]>p[j]))
def snapshot(r):
    return {k:getattr(r,k) for k in ['id','uid','mode','kind','main','wide','source','exact','ref','bl','step','state','free','review']}
def later(path,x,now):
    for j,(h,t,p,c,w,q) in enumerate(path):
        if x in c:
            y=w[c.index(x)]
            assert y==t[h.index(x)]
            return dict(extra=j,revised=int(now!=y),written=y)
    raise ValueError(x)
def main():
    m={i:(a,b) for i,a,b in lines('blocks')};d=read('timing.csv')
    prior={(k,n):(b,s,ph,prev,path) for k,n,b,s,ph,prev,path in lines('prior')}
    inv=read('inventory.csv').set_index('key')
    ix=defaultdict(list)
    for k,n,b,s,ph,code,c,w,q,ed,total in lines('matches'):
        ix[inv.at[k,'uid'],inv.at[k,'mode'],inv.at[k,'platform'],b,s,code].append((k,n,ph,c,w,q,total-ed-int(set(q)!=set(c))))
    out=[];audit=[];log=[];re=[];alternatives=[];skim=[]
    for r in d.itertuples():
        l,h=m[r.id]
        rec=snapshot(r)
        a,b=[prior[i] for i in [(r.left,r.ln),(r.right,r.rn)]]
        assert a[-1]==l[0] and b[-1]==h[0]
        equal=a[2]==b[2] and a[:2]==b[:2] and a[-1][-1]==b[-1][-1] and inv.at[r.left,'platform']==inv.at[r.right,'platform']
        ok=a[3] is not None and b[3] is not None and a[3]==b[3]
        audit.append(dict(**rec,common_previous=int(ok),full_history=int(equal),previous_available=int(a[3]!=None and b[3]!=None)))
        for side,key,n,s,x in [('a',r.right,r.rn,h,r.A),('b',r.left,r.ln,l,r.B)]:
            v=features(s[0],s[1],x)
            z=later(s[1:],x,v['at1'])
            assert z['extra']+1==getattr(r,side+'_wait') and z['written']==getattr(r,side+'_written')
            block,step,_,_,_=prior[key,n]
            digest=sha(js.dumps(s[1][:3]))
            candidates=ix[r.uid,r.mode,inv.at[key,'platform'],block,step+1,digest]
            ref=[y for y in candidates if y[:2]==(key,n+1)]
            assert len(ref)==1,(r.id,key,step,n,ref)
            path=ref[0][2]
            key1=sha(js.dumps([r.uid,r.mode,block,step+1,path,digest,s[1][-1],x]))
            strict=[];loose=[]
            for kk,nn,ph,c,w,q,ed in candidates:
                if [s[1][1][s[1][0].index(e)] for e in c]!=w:continue
                if q!=s[1][-1]:continue
                g=inv.at[kk,'grade']
                action=int(x in c)
                match=int(ph==path)
                loose.append(action)
                if match:strict.append(action)
                if action!=int(z['extra']==0):
                    alternatives.append(dict(id=r.id,side=side,key1=key1,uid=r.uid,mode=r.mode,kind=r.kind,full_history=match,
                          original=key,original_n=n+1,alternative=kk,alt_n=nn,original_now=int(z['extra']==0),grade=inv.at[key,'grade'],alternative_grade=g,alt_edits=ed,
                          alternative_writes=js.dumps(c).decode(),natural=int(q==c)))
            assert strict
            out.append(dict(**rec,**v,**z,key=key,n=n+1,side=side,key1=key1,full_history=int(equal),actions=len(set(strict)),loose=len(set(loose)),
                         copies=len(strict),current_grade=inv.at[key,'grade'],recorded_grade=getattr(r,'goldB' if side=='a' else 'goldA'),
                         now=int(z['extra']==0),complete=inv.at[key,'complete']))
        if not ok:continue
        prev=a[3][-1];idx=prev[0];probs=prev[2];cur=l[0]
        assert l[0][:3]==h[0][:3]
        # Elect the higher-confidence candidate at the preceding step, position resolves ties.
        x=min([r.A,r.B],key=lambda j:(-probs[idx.index(j)],j))
        v=features(prev,cur,x)
        focus=min(cur[0],key=lambda j:(-probs[idx.index(j)],j))
        waitBranch=h if x==r.A else l
        nowBranch=l if x==r.A else h
        assert nowBranch[0][3:5]==[[x],[v['at1']]]
        y=next(w[c.index(x)] for _,_,_,c,w,_ in waitBranch if x in c)
        rev=int(y!=v['at1'])
        other=waitBranch[0][3][0];j=cur[0].index(other)
        re.append(dict(**rec,**v,full_history=int(equal),top_remaining=int(x==focus),target_A=int(x==r.A),
             tied_prev=int(probs[idx.index(r.A)]==probs[idx.index(r.B)]),other=other,p_other=cur[2][j],
             d_other=cur[2][j]-probs[idx.index(other)],switch_other=int(cur[1][j]!=prev[1][idx.index(other)]),
             order_gap=v['p1']-cur[2][j],old_gap=v['p0']-probs[idx.index(other)],wait_token=y,
             later_change=rev,now_grade=r.goldA if x==r.A else r.goldB,wait_grade=r.goldB if x==r.A else r.goldA,
             effect=r.delta*(1 if x==r.A else -1)))
    save(audit,'audit.csv');save(out,'at_plus1.csv.gz');save(re,'shifted.csv.gz');save(alternatives,'alternatives.csv')
    a=pd.DataFrame(out);w=pd.DataFrame(re)
    print('full histories',pd.crosstab(pd.DataFrame(audit).full_history,d.exact))
    print('original',a.groupby(['kind','actions','loose']).agg({'key1':['size','nunique'],'id':'nunique'}))
    print('shifted',len(w))
    print(w[w.main==1].groupby(['full_history','mode','kind']).agg({'uid':['size','nunique'],'top_remaining':'sum','effect':lambda y:y.abs().sum()}))
    print('alternatives',len(alternatives))
if __name__=='__main__':main()

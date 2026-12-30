"""Measure evidence written before a changed prediction and isolate the first forced difference."""
from pathlib import Path
import orjson as js,gzip,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'))
def lines(n):return map(js.loads,gzip.open(D/(n+'.jsonl.gz')))
def save(x,k):pd.DataFrame(x).to_csv(D/k,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if k.endswith('.gz') else None)
vocab=js.loads((D/'vocab.json').read_bytes())
def text(k):return vocab[str(k)]
def role(k):
    y=text(k).strip()
    if not y:return 'space'
    if any(w.isdigit() for w in y):return 'number'
    if any(w.isalpha() for w in y):return 'word'
    return 'symbol'
def fmt(co):return ' '.join(f'{k}:{text(v)!r}' for k,v in co.items())
def final(path):return {j:v for h,t,p,c,w,q in path for j,v in zip(c,w)}
def stat(r,path,side,ctrl):
    pos,other=(r.A,r.B) if side=='a' else (r.B,r.A)
    h0,t0,p0,c0,w0,_=path[0];old=t0[h0.index(pos)];other0=t0[h0.index(other)]
    assert c0==[other] and w0==[other0]
    z={};timeline=[];revealed={};turn=[];other_flips=[]
    prior={};trigger={};witness={}
    for i,(h,t,p,c,w,q) in enumerate(path):
        m=h.index(pos);top=t[m];prob=p[m]
        assert set(h)==set(h0)-set(revealed)
        now={j:k for j,k in zip(h,t) if j!=pos}
        if i:
            changed=sum(v!=prior[j] for j,v in now.items());other_flips.append((changed,len(now)))
            if top!=timeline[-1][0]:
                if not turn:trigger=last.copy();witness=revealed.copy()
                turn.append(i)
        timeline.append((top,prob))
        if pos in c:
            assert w[c.index(pos)]==top
            break
        last=dict(zip(c,w));revealed.update(last);prior=now
    assert i and pos in c
    first=turn[0] if turn else 0
    key=r.id
    start=p0[h0.index(pos)]
    bf=getattr(r,'bf_'+side)
    start_agree=int(bf==old) if pd.notna(bf) else None
    end_agree=int(bf==top) if pd.notna(bf) else None
    bf_motion='unknown' if start_agree is None else 'toward' if start_agree<end_agree else 'away' if start_agree>end_agree else 'other' if old!=top else 'same'
    z.update(id=key,uid=r.uid,mode=r.mode,kind=r.kind,side=side,pos=pos,other=other,old=old,new=top,
        old_text=text(old),new_text=text(top),old_role=role(old),new_role=role(top),partner_text=text(other0),same_initial=int(old==other0),
        before_left=int(other<pos),adjacent=int(abs(other-pos)==1),distance=abs(other-pos),wait=i,first=first,
        phase='never' if not first else 'immediate' if first==1 else 'late',turns=len(turn),changed=int(old!=top),
        return_old=int(bool(turn) and old==top),initial_p=start,partner_p=p0[h0.index(other)],p1=timeline[1][1],final_p=prob,
        dp=prob-start,confidence_up=int(prob>start),flips1=other_flips[0][0],remaining1=other_flips[0][1],
        affected=int(other_flips[0][0]>0),near_context=int(any(abs(j-pos)==1 for j in revealed)),n_context=len(revealed),
        new_left=sum(j<pos for j in revealed),new_right=sum(j>pos for j in revealed),context=fmt(revealed),
        first_cue=fmt(trigger),first_context=fmt(witness),cue_adj=int(any(abs(j-pos)==1 for j in trigger)) if turn else None,
        bf=bf,bf_motion=bf_motion,initial_agree=start_agree,final_agree=end_agree,sequence=js.dumps(timeline).decode())
    return z
def controlled(d):
    c=read('controlled').set_index('id');a=read('arms').set_index(['id','arm'])
    m={(u['id'],u['arm']):u for u in lines('control')}
    seq={(i,s):t for i,s,t in lines('suffix')}
    items=[];by=[]
    for r in d[d.source=='H94'].itertuples():
        i=r.id
        assert len({m[i,k]['prefix'] for k in 'ABCE'})==1
        for arm,f,side in [('B','C','a'),('A','E','b')]:
            left,right=m[i,arm]['steps'],m[i,f]['steps']
            z=stat(r,left,side,1);pos=z['pos'];k=z['wait']
            assert left[:k]==right[:k] and left[k][:4]==right[k][:4] and left[k][5]==right[k][5]
            w1,w2=[dict(zip(p[k][3],p[k][4])) for p in (left,right)]
            assert w2[pos]==z['old'] and w1[pos]==z['new'] and w2=={**w1,pos:z['old']}
            v,t=seq[i,arm],seq[i,f]
            assert all(p[j]==val for p,path in [(v,left),(t,right)] for j,val in final(path).items() if j<len(p))
            if not z['changed']:assert v==t and left==right
            u,b=a.loc[i,arm],a.loc[i,f]
            assert u.score==c.at[i,arm] and b.score==c.at[i,f]
            effect=int(u.score-b.score)
            diff=[j for j in range(32) if j!=pos and v[j:j+1]!=t[j:j+1]]
            z.update(natural=arm,forced=f,ref=r.ref,bl=r.bl,step=r.step,grade_n=u.score,grade_f=b.score,
                effect=effect,verdict={1:'help',-1:'harm',0:'tie'}[effect],eos_n=u.eos,eos_f=b.eos,
                cap_delta=u.eos-b.eos,natural_reason=u.reason,forced_reason=b.reason,noninteger=int('expression' in u.reason+b.reason),
                n_diff=len(diff),other_change=int(bool(diff)),only_value=int(z['changed'] and not diff),
                left_diff=sum(j<pos for j in diff),right_diff=sum(j>pos for j in diff),
                visible_remaining=len(left[k][0])-len(w1),first_other=min(diff,default=None))
            if k+1<len(left):
                L,R=left[k+1],right[k+1];assert L[0]==R[0]
                z.update(post_flip=sum(x!=y for x,y in zip(L[1],R[1])),post_order=int(L[3]!=R[3]),post_dp=np.mean(np.abs(np.subtract(L[2],R[2]))))
            for dist in [32,64,128,256,512]:
                x,y=v[dist:dist+32],t[dist:dist+32]
                by.append(dict(id=i,side=side,offset=dist,natural=len(x),forced=len(y),different=int(x!=y) if x or y else None,
                    changed=sum(a!=b for a,b in zip(x,y)) if min(len(x),len(y))==32 else None))
            items.append(z)
    save(items,'direct.csv');save(by,'downstream.csv')
    print(pd.DataFrame(items).groupby(['mode','kind','verdict']).size(),flush=True)
def main():
    d=read('timing').merge(read('teacher'),on='id',validate='1:1')
    controlled(d)
    m={i:(a,b) for i,a,b in lines('blocks')};out=[];pairs=[]
    for r in d.itertuples():
        L,R=m[r.id];assert L[0][:3]==R[0][:3]
        y=[]
        for path,side in [(R,'a'),(L,'b')]:
            z=stat(r,path,side,0)
            for x in ['changed','wait','first','turns']:assert getattr(r,side+'_'+x)==z[x]
            z.update(main=r.main,wide=r.wide,exact=r.exact,source=r.source,ref=r.ref,state=r.state,free=r.free,delta=r.delta,
                    delayed_minus_now=r.delta*(1 if side=='a' else -1),bl=r.bl,step=r.step)
            out.append(z);y.append(z)
        a,b=y;changed=a['changed']+b['changed']
        u=next((x for x in y if x['changed']),{})
        same=int(a['same_initial'])
        pairs.append(dict(id=r.id,uid=r.uid,mode=r.mode,kind=r.kind,source=r.source,exact=r.exact,ref=r.ref,main=r.main,wide=r.wide,free=r.free,
            primary=r.primary,state=r.state,delta=r.delta,n_revision=changed,adjacent=a['adjacent'],same_initial=same,
            n_immediate=sum(x['first']==1 for x in y),n_near=sum(x['near_context'] for x in y),
            side=u.get('side') if changed==1 else None,revision_gain=u.get('delayed_minus_now') if changed==1 else None,
            bf_motion=u.get('bf_motion') if changed==1 else None,confidence_up=u.get('confidence_up') if changed==1 else None,
            left_first=u.get('before_left') if changed==1 else None,phase=u.get('phase') if changed==1 else None))
    save(out,'delays.csv.gz');save(pairs,'pairs.csv')
    print('Contrasts',len(d),'delays',len(out),'distinct states',d.state.nunique(),'primary',d.main.sum())
if __name__=='__main__':main()

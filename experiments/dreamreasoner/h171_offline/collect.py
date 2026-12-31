"""Reconstruct three-way comparisons. Never treat H82 full-BF scores as local."""
import os,sys,hashlib,gzip,zipfile,io
from pathlib import Path
import orjson as js,pandas as pd,numpy as np
from collections import Counter
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path.cwd()/'out'; O=R/'h171_offline';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
cv=pd.read_csv(R/'h169_offline/coverage.csv').set_index('key')
iv=pd.read_csv(R/'h111_offline/coverage.csv').set_index('key')
sha=v.sha
def save(d,k):
    pd.DataFrame(d).to_csv(O/(k+'.csv.gz'),index=False,float_format='%.13g',compression={'method':'gzip','mtime':0})
def trace(k,raw):
    r=cv.loc[k];assert sha(raw)==r.sha
    pre=hashlib.sha256(js.dumps(['H200',r.uid]))
    prev=None;seen={};nlocal=0
    for n,z in enumerate(v.lines(raw),1):
        b=z['block'];h=z['hidden'];t=z['tokens'];q=z['q'];c=z['chosen'];p=z['probs']
        if b!=prev:
            if prev is not None:pre.update(js.dumps([prev,sorted(seen.items())]))
            prev=b;seen={}
        if 'local_probs' in z:
            st=sha(js.dumps([pre.hexdigest(),b,sorted(seen.items()),h]))
            yield (r.uid,r['mode'],st),n,z
            nlocal+=1
        w=z.get('written',z.get('committed_tokens'))
        if w is None:w=[t[h.index(i)] for i in c]
        seen.update(zip(c,w))
    assert n==r.steps and nlocal==iv.at[k,'gates'],(k,n,nlocal)
def margin(q):return max(q)-sorted(q)[-2]
def record(k,idx,n,z,bt,bp,ref):
    uid,m,st=idx
    h=z['hidden'];a=h.index(z['q'][0]);q=z['probs'];l=z['local_probs'];t=z['tokens'];lt=z['local_tokens']
    assert all(len(x)==len(h) for x in (q,l,t,lt,bp,bt))
    def win(p):return min(range(len(h)),key=lambda i:(-p[i],i!=a,h[i]))
    f=win(bp);j=win(l);c=j if margin(l)>=.01 else a
    assert win(q)==a and h[j]==z['local'] and max(q)<=.6 and margin(q)<=.02
    if ref=='H35':
        assert h[f]==z['bf_top'] and h[c]==z['chosen'][0] and (c!=a)==z['swap']
    Q,L,B=np.array([q,l,bp],float)*100
    def terms(e):
        center=e.mean();res=e-center
        return [center,abs(center),np.sqrt(np.mean(res**2)),np.sqrt(np.mean(e**2)),np.mean(abs(e))]
    row=dict(key=k,uid=uid,mode=m,state=st,src=cv.at[k,'src'],ref=ref,n=n,block=z['block'],step=z['step'],size=len(h),
        a=h[a],local=h[j],bf=h[f],chosen=h[c],qgap=100*margin(q),lgap=100*margin(l),bgap=100*margin(bp),
        proposal=int(j!=a),swap=int(c!=a),mismatch=int(a!=f),raw_net=int(j==f)-int(a==f),net=int(c==f)-int(a==f),
        fixed=int(a!=f and c==f),spoiled=int(a==f and c!=a),other=int(a!=f and c!=a and c!=f),
        kind='Same' if f==a else 'Pure' if all(t[i]==bt[i] for i in [a,f]) else 'Mixed',
        strict=int(t==bt),same3=int(t==bt==lt),untied=int(min(margin(q),margin(bp),margin(l))>0),
        q_loss=B[f]-B[a],h_loss=B[f]-B[c],gain=B[c]-B[a],
        q_pair=Q[f]-Q[a],l_pair=L[f]-L[a],bf_pair=B[f]-B[a],qtoken=t[a],btoken=bt[a])
    for col,d,e in zip(['signed','common','relative','rms','mae'],terms(Q-B),terms(L-B)):
        row['q_'+col]=d;row['l_'+col]=e;row['gain_'+col]=d-e
    row['gain_pair']=abs(row['q_pair']-row['bf_pair'])-abs(row['l_pair']-row['bf_pair'])
    row['hit_pair']=int(L[f]>L[a])
    return row
def extract():
    rows=[];loc={};seen={};extra=[];other={}
    for k,r in cv.query("src=='H35'").iterrows():
        raw=(next(v.P.glob('dream_h35_bf*'))/(k+'.jsonl.gz')).read_bytes()
        for idx,n,z in trace(k,raw):
            assert idx not in seen
            seen[idx]=(z['probs'],z['local_probs'],z['bf_probs'])
            rows.append(record(k,idx,n,z,z['bf_tokens'],z['bf_probs'],'H35'))
    save(rows,'gates')
    print('H35',len(rows),flush=True)
    for k,r in iv.query("src=='H17'").iterrows():
        with zipfile.ZipFile(Path('reports/dreamreasoner_run_index')/r.archive) as z:other[k]=z.read(r.member)
    with zipfile.ZipFile(Path('reports/dreamreasoner_run_index/h31/review/source.zip')) as z:
        for name in z.namelist():
            k=name.split('/')[-1].split('.')[0]
            if name.endswith('.jsonl.gz') and k in cv.index and cv.at[k,'src']=='H31':other[k]=z.read(name)
    assert len(other)==39,len(other)
    for k,raw in other.items():
        for idx,n,z in trace(k,raw):
            if idx in seen:
                assert (z['probs'],z['local_probs'])==seen[idx][:2]
                status='duplicate_H35'
            elif idx in loc:
                assert (z['probs'],z['local_probs'])==(loc[idx][2]['probs'],loc[idx][2]['local_probs'])
                status='duplicate_aux'
            else:
                status='unmatched';loc[idx]=(k,n,z)
            extra.append(dict(key=k,n=n,state=idx[2],status=status,mode=idx[1],uid=idx[0]))
    refs={}
    for k,r in cv.query("src=='H115'").iterrows():
        for a in v.lines(v.checked('traces/'+k[4:]+'.jsonl.gz')):
            idx=(r.uid,r['mode'],a['state'])
            if idx not in loc:continue
            u=loc[idx][2]
            if (u['probs'],u['tokens'],u['q'][0])!=(a['probs'],a['tokens'],a['qpos']):continue
            assert idx not in refs or refs[idx]==(a['bf_tokens'],a['bf_probs'])
            refs[idx]=(a['bf_tokens'],a['bf_probs'])
    aux=[record(k,idx,n,z,*refs[idx],'H115') for idx,(k,n,z) in loc.items() if idx in refs]
    save(pd.DataFrame(aux,columns=rows[0].keys()),'extra_matched')
    for r in extra:
        if r['status']=='unmatched' and (r['uid'],r['mode'],r['state']) in refs:r['status']='matched_H115'
    save(extra,'extra_inventory')
    print('auxiliary',Counter(r['status'] for r in extra),flush=True)
    check=[]
    for k,raw in v.rawstream(set(cv[cv.src=='H82'].index)):
        assert sha(raw)==cv.at[k,'sha']
        n=0
        for z in v.lines(raw):
            if not z.get('bf_probs'):continue
            assert z['local_probs']==z['bf_probs'] and z['local_tokens']==z['bf_tokens']
            n+=1
        assert n==cv.at[k,'paired']
        check.append(dict(key=k,mode=cv.at[k,'mode'],full_as_local=n))
    assert sum(x['full_as_local'] for x in check)==81823
    pd.DataFrame(check).to_csv(O/'h82_audit.csv',index=False)
    print('H82 full as local verified',len(check))
if __name__=='__main__':extract()

"""Paired K4/V4 and BF16 at the very same state. CPU only."""
import os,sys,hashlib,gzip,math
from pathlib import Path
import orjson as js,pandas as pd,numpy as np
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path.cwd()/'out';O=R/'h172_offline';O.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'h144_offline'))
import inventory as v
cv=pd.read_csv(R/'h169_offline/coverage.csv').query('paired>0').set_index('key')
def get(src):
    want=set(cv[cv.src==src].index)
    if src=='H115':
        for k in sorted(want):yield k,v.checked('traces/'+k[4:]+'.jsonl.gz')
    else:yield from v.rawstream(want)
def margin(p,j):
    y=max(p[:j]+p[j+1:])
    return math.log(max(p[j],1e-30)/max(y,1e-30))
def extract(src):
    counts=[];seen=set()
    with gzip.open(O/(src+'.csv.gz'),'wt',encoding='utf8',newline='') as f:
        import csv
        writer=None
        for k,raw in get(src):
            r=cv.loc[k]
            if src!='H115':assert v.sha(raw)==r.sha
            assert k not in seen;seen.add(k)
            pre=hashlib.sha256(js.dumps(['H200',r.uid]));prev=None;vis={}
            cnt=slots=forced=selected=full=0
            for n,z in enumerate(v.lines(raw),1):
                b=z['block'];h=z['hidden'];t=z['tokens'];p=z['probs']
                if src!='H115':
                    if prev!=b:
                        if prev is not None:pre.update(js.dumps([prev,sorted(vis.items())]))
                        prev=b;vis={}
                    if z.get('bf_probs') and len(z['bf_probs'])==len(h) and len(h)>1 and max(p)<=.9:
                        sid=v.sha(js.dumps([pre.hexdigest(),b,sorted(vis.items()),h]))
                    c=z['chosen'];w=z.get('written',z.get('committed_tokens'))
                    if w is None:w=[t[h.index(i)] for i in c]
                    vis.update(zip(c,w))
                    q=z['q']
                else:q=[z['qpos']];sid=z['state']
                if not z.get('bf_probs') or len(z['bf_probs'])!=len(h):continue
                bp=z['bf_probs'];bt=z['bf_tokens'];cnt+=1;slots+=len(h)
                if max(p)>.90:continue
                forced+=1
                if len(h)<2:continue
                assert len(q)==1 and p[h.index(q[0])]==max(p)
                a=h.index(q[0]);j=min(range(len(h)),key=lambda i:(-bp[i],i!=a,h[i]))
                gate=b>=32 and max(p)<=.60 and max(p)-sorted(p)[-2]<=.02
                if src=='H35':assert gate==z['gate'] and h[j]==z['bf_top']
                if src=='H115':assert gate and h[j]==z['bfpos']
                g=margin(p,a);bg=margin(bp,j)
                m=mid=agree=0
                if z.get('top2_probs'):
                    x,y=z['top2_probs'][a][:2]
                    assert x>=y and x>0
                    m=math.log(x/max(y,1e-30));mid=1;agree=int(t[a]==z['top2_ids'][a][0])
                full+=int('bf_top2_probs' in z)
                selected+=1
                row=dict(src=src,key=k,uid=r.uid,mode=r['mode'],state=sid,n=z['n'] if src=='H115' else n,
                    block=b,step=z['step'],masks=len(h),gate=int(gate),qpos=h[a],bfpos=h[j],
                    order=int(j!=a),token=int(t[a]!=bt[a]),token_bf=int(t[j]!=bt[j]),
                    qt=t[a],bt=bt[a],qmax=max(p),bmax=max(bp),g=g,bg=bg,m=m if mid else '',top_ok=agree if mid else '',
                    h17=int(z['chosen'][0]!=h[j]) if src=='H35' else '',
                    strict=int(t==bt),fingerprint=v.sha(js.dumps([t,p,bt,bp])))
                if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
                writer.writerow(row)
            assert cnt==r.paired and slots==r.slots,(k,cnt,r.paired,slots,r.slots)
            counts.append(dict(src=src,key=k,mode=r['mode'],uid=r.uid,paired=cnt,slots=slots,forced=forced,competitive=selected,bf_top2=full,sha=v.sha(raw)))
    assert seen==set(cv[cv.src==src].index)
    a=pd.DataFrame(counts);a.to_csv(O/(src+'_coverage.csv'),index=False)
    print(src,len(a),a[['paired','forced','competitive','bf_top2']].sum().to_dict(),flush=True)
if __name__=='__main__':
    for src in sys.argv[1:] or ['H64','H84','H35','H115','H82','H104']:extract(src)

"""Recover four pre-choice BF16 vectors per position from verified H64 and H82-A."""
from pathlib import Path
import os,json,gzip,hashlib,zipfile,orjson as js,itertools
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
D=Path('out/h129_offline');D.mkdir(exist_ok=True,parents=True)
P=Path.home()/'Downloads';H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip'
U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
def sha(b):return hashlib.sha256(b).hexdigest()
def checked(k,f):
    root=Path('out')/('h'+str(k)+'_offline')
    m={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text().splitlines()}
    assert sha((root/f).read_bytes())==m[f]
    return root/f
def save(x,f):
    pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
inv=pd.read_csv(checked(125,'inventory.csv'))
x=pd.read_csv(checked(128,'responses.csv.gz'),low_memory=False)
index={a['job']['key']:a for a in js.loads((H/'index.json').read_bytes())}
assert set(index)==set(inv[inv.src=='H64'].key)
with zipfile.ZipFile(Z) as z:
    assert set(inv[inv.src=='H82'].key)=={s.split('/')[-2] for s in z.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}
states={(r['key'],r['n']):r['state'] for r in map(js.loads,gzip.open(checked(123,'input/blocks.jsonl.gz')))}
x['state']=[states[r.left,r.ln] for r in x.itertuples()]
assert all(states[r.right,r.rn]==r.state for r in x.itertuples())
need=defaultdict(set)
for r in x.itertuples():need[r.state].add((r.A,r.B))
f=Path('out/h107_offline/states.jsonl.gz')
assert sha(f.read_bytes())=='53e05291d52c2e8654fdb4f8c3d87f3ce622e0d6cb76c894f466d188a66dfc76'
paths={}
for r in map(js.loads,gzip.open(f)):
    if r['state'] in need:paths[r['key'],r['n']]=sha(js.dumps(r['past']))
x['same_past']=[paths.get((r.left,r.ln))==paths.get((r.right,r.rn),'!') for r in x.itertuples()]
print('Requested',len(need),'states',len(x),'rows',flush=True)
def snap(u):return [u['hidden'],u['tokens'],u['probs'],u['q']]
def scan(r):
    if r.src=='H64':
        m=index[r.key];tr=(H/r.key/'trace.jsonl.gz').read_bytes();buf=(H/r.key/'hidden.bf16').read_bytes()
    else:
        with zipfile.ZipFile(Z) as z:
            def get(s):return z.read(U+r.key+'/'+s)
            m=js.loads(get('meta.json'));tr=get('trace.jsonl.gz');buf=get('hidden.bf16')
    assert m['layers']==[8,17,26,35] and sha(tr)==r.sha and sha(buf)==r.hidden_sha and len(buf)==r.bytes
    raw=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
    pre=hashlib.sha256();offset=0;nc=0;records=[];ids=[];pairs=[];capt=[]
    for bl,gr in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),key=lambda p:p[1]['block']):
        gr=list(gr);vis={}
        for ix,(n,u) in enumerate(gr):
            h,t,p,q=snap(u);c=u['chosen'];cap=u.get('capture')
            if cap or u.get('h64_index') is not None:
                slots=cap['positions'] if cap else list(range(32))
                assert (cap['offset'] if cap else u['h64_index']*32*32768)==offset*8192
                nc+=1
                state=sha(js.dumps([r.uid,r.mode,bl,ix,u['step'],pre.hexdigest(),sorted(vis.items()),snap(u)]))
                rank=sorted(h,key=lambda k:(-p[h.index(k)],k not in q,k))
                def loc(i):return offset+slots.index(i)+np.arange(4)*len(slots)
                if state in need:
                    past=sha(js.dumps([snap(g)[:3] for _,g in gr[:ix]]))
                    for a,b in sorted(need[state]):
                        if a not in slots or b not in slots:continue
                        pairs.append(dict(key=r.key,src=r.src,n=n,state=state,A=a,B=b,past=past,rank_a=rank.index(a),rank_b=rank.index(b),a0=t[h.index(a)],b0=t[h.index(b)],uid=r.uid,mode=r.mode))
                        capt.append(raw[np.stack([loc(a),loc(b)])])
                if len(c)==1 and c[0] in slots and len(h)>=2:
                    i=c[0];j=next(y for y in rank if y!=i)
                    assert j in slots
                    v=gr[ix+1][1];jj=v['hidden'].index(j)
                    p1=v['probs'][jj];different=int(v['tokens'][jj]!=t[h.index(j)])
                    records.append(dict(key=r.key,n=n,uid=r.uid,mode=r.mode,src=r.src,domain=r.domain,block=bl,step=u['step'],masks=len(h),
                        i=i,j=j,pi=p[h.index(i)],pj=p[h.index(j)],equal=int(t[h.index(i)]==t[h.index(j)]),
                        changed=different,loss=p[h.index(j)]-p1*(1-different),rank_i=rank.index(i)))
                    ids.append([loc(i),loc(j)])
                offset+=4*len(slots)
            for i in c:vis[i]=t[h.index(i)]
        pre.update(js.dumps([bl,sorted(vis.items())]))
    assert len(raw)==offset and nc==r.captures
    if ids:
        v=(raw[np.array(ids)].astype(np.uint32)<<16).view(np.float32)
        assert np.isfinite(v).all()
        norms=np.sqrt(np.einsum('ijkl,ijkl->ijk',v,v))
        assert np.min(norms)>0
        v/=norms[:,:,:,None]
        cos=np.einsum('ijk,ijk->ij',v[:,0],v[:,1])
        drift=np.einsum('ijkl,ijkl->ijk',v[:,:,1:],v[:,:,:-1])
        for k,row in enumerate(records):
            row.update({f's{j}':a for j,a in enumerate(cos[k])})
            for g in (0,1):
                row.update({f'n{g}{j}':a for j,a in enumerate(np.log(norms[k,g]))})
                row.update({f'd{g}{j}':a for j,a in enumerate(drift[k,g])})
    return dict(key=r.key,scanned=nc,one_side=len(records),direct=len(pairs)),records,pairs,capt
log=[];single=[];pairs=[];vec=[]
with ThreadPoolExecutor(max_workers=2) as pool:
    for i,(l,r,p,c) in enumerate(pool.map(scan,inv.itertuples()),1):
        log.append(l);single.extend(r);pairs.extend(p);vec.extend(c)
        if i%50==0:print('Verified',i,'one side',len(single),'matched',len(pairs),flush=True)
save(inv.merge(pd.DataFrame(log),on='key',validate='1:1'),'inventory.csv')
save(single,'single.csv.gz')
b=pd.DataFrame(pairs);b['slot']=b.index
save(b,'slots.csv')
v=np.stack(vec);assert v.shape==(len(b),2,4,4096)
np.save(D/'pairs_bf16.npy',v)
y=x.merge(b,on=['state','A','B','a0','b0','uid','mode'],how='left',validate='m:m')
y['aligned']=[r.same_past and paths.get((r.left,r.ln))==r.past for r in y.itertuples()]
y['linked']=y.slot.notna()
save(y['id source uid mode kind fid state linked key n slot same_past aligned rank_a rank_b'.split()],'links.csv.gz')
z=y[y.linked].copy()
assert z.groupby(['state','A','B'])[['bound','immediate']].nunique().max().max()==1
save(z,'bilateral.csv.gz')
print('Linked',len(z),z.groupby('source').agg({'fid':'nunique','id':'nunique','uid':'nunique','aligned':'sum'}))
print('All captures',inv.captures.sum(),'one side',len(single),'slots',len(b))

"""Read all available H64/H82-A captures without changing their archives."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,hashlib,orjson as js,gzip,itertools
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads';H=P/'dream_h64_pilot100_4x32_24576_v1'
Z=P/'H82A_verified/H82A_H81_20261228_052240_0nLmfx.zip';U='dream_h82a_fullbf_order_4layers_24576_v1/results/'
def sha(b):return hashlib.sha256(b).hexdigest()
refs={}
def src(h,k):
    d=D.parent/f'h{h}_offline'
    man={a[66:]:a[:64] for a in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
    f=d/k;assert sha(f.read_bytes())==man[k]
    refs[str(h)+'/'+k]=man[k]
    return f
def read(n,k):return pd.read_csv(src(n,k),low_memory=False)
def save(t,name):pd.DataFrame(t).to_csv(D/name,index=False,lineterminator='\n',float_format='%.13g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
def decode(v):return (v.astype('uint32')<<16).view('float32')
def analyze(v):
    x=decode(v);norm=np.linalg.norm(x,axis=-1);assert (norm>0).all() and np.isfinite(norm).all()
    z=x/norm[...,None]
    return np.column_stack([np.log(norm).reshape(len(x),8),(z[:,0]*z[:,1]).sum(-1),(z[:,:,1:]*z[:,:,:-1]).sum(-1).reshape(len(x),6)])
if __name__=='__main__':
    iv=read(129,'inventory.csv')
    ix={a['job']['key']:a for a in js.loads((H/'index.json').read_bytes())}
    assert set(ix)==set(iv[iv.src=='H64'].key)
    with zipfile.ZipFile(Z) as z:assert set(iv[iv.src=='H82'].key)=={s.split('/')[-2] for s in z.namelist() if s.endswith('/hidden.bf16') and s.startswith(U)}
    hist=read(129,'slots.csv');pre=read(133,'events.csv')
    pairs=pd.concat([hist[['key','n','A','B']],pre[['key','n','A','B']]]).drop_duplicates().reset_index(drop=True)
    pairs['slot']=pairs.index
    target={(k,int(n)):list(zip(y.A,y.B,y.slot)) for (k,n),y in pairs.groupby(['key','n'])}
    raw=np.zeros((len(pairs),2,4,4096),dtype='<u2')
    def job(r):
        if r.src=='H64':
            m=ix[r.key];tr=(H/r.key/'trace.jsonl.gz').read_bytes();buf=(H/r.key/'hidden.bf16').read_bytes()
        else:
            with zipfile.ZipFile(Z) as z:
                def get(name):return z.read(U+r.key+'/'+name)
                tr=get('trace.jsonl.gz');buf=get('hidden.bf16');m=js.loads(get('meta.json'))
        assert sha(buf)==r.hidden_sha and sha(tr)==r.sha and len(buf)==r.bytes and m['layers']==[8,17,26,35]
        v=np.frombuffer(buf,dtype='<u2').reshape(-1,4096)
        indices=[];items=[];offs=0;slots=[]
        for bl,gr in itertools.groupby(enumerate(map(js.loads,gzip.decompress(tr).splitlines()),1),key=lambda p:p[1]['block']):
            gr=list(gr)
            for ii,(n,u) in enumerate(gr):
                cap=u.get('capture')
                if not cap and u.get('h64_index') is None:continue
                h=u['hidden'];t=u['tokens'];p=u['probs'];q=u['q'];c=u['chosen'];bt=u['bf_tokens']
                pos=cap['positions'] if cap else list(range(32))
                assert offs*8192==(cap['offset'] if cap else u['h64_index']*32*32768)
                def idx(a,b):return np.array([pos.index(a),pos.index(b)])[:,None]+offs+len(pos)*np.arange(4)
                for a,b,i in target.get((r.key,n),[]):
                    raw[i]=v[idx(a,b)]
                    slots.append(dict(slot=i,uid=r.uid,mode=r.mode,bl=bl,step=u['step'],a0=t[h.index(a)],b0=t[h.index(b)],kind='Pure' if all(t[h.index(j)]==bt[h.index(j)] for j in [a,b]) else 'Mixed',
                        current=sha(js.dumps([r.uid,r.mode,bl,a,b,[h,t,p]]))))
                a,b=sorted(h,key=lambda k:(-p[h.index(k)],k not in q,k))[:2]
                indices.append(idx(a,b))
                row=dict(key=r.key,uid=r.uid,src=r.src,mode=r.mode,n=n,bl=bl,step=u['step'],masks=len(h),a=a,b=b,pa=p[h.index(a)],pb=p[h.index(b)],
                    kind='Pure' if all(t[h.index(j)]==bt[h.index(j)] for j in [a,b]) else 'Mixed',chosen=len(c))
                for label,j in [('a',a),('b',b)]:
                    hist0=[]
                    for _,z in gr[ii:]:
                        hist0.append(z['tokens'][z['hidden'].index(j)])
                        if j in z['chosen']:break
                    assert j in z['chosen']
                    row[label+'_first']=next((k for k,y in enumerate(hist0) if y!=hist0[0]),0)
                    row[label+'_wait']=len(hist0)-1
                    row[label+'_change']=int(hist0[0]!=hist0[-1])
                items.append(row)
                offs+=len(pos)*4
        assert n==r.passes and len(items)==r.captures and offs==len(v)
        if items:
            names=[f'{p}{i}' for p in ['na','nb','cos'] for i in [8,17,26,35]]+[f'{p}{i}' for p in ['da','db'] for i in [17,26,35]]
            for j in range(0,len(indices),128):
                arr=analyze(v[np.array(indices[j:j+128])])
                for a,b in zip(items[j:j+128],arr):a.update(dict(zip(names,b)))
        return items,slots
    allrows=[];linked=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(items,slots) in enumerate(pool.map(job,iv.itertuples()),1):
            allrows.extend(items);linked.extend(slots)
            if i%50==0:print('verified',i,len(allrows),len(linked),flush=True)
    lk=pairs.merge(pd.DataFrame(linked),on='slot',validate='1:1')
    assert len(lk)==len(pairs)
    for h,k,df in [(129,'pairs_bf16.npy',hist),(133,'pre.npy',pre)]:
        ids=df[['key','n','A','B']].merge(pairs,on=['key','n','A','B'],validate='m:1').slot
        assert np.array_equal(raw[ids],np.load(src(h,k)))
    save(iv,'inventory.csv');save(allrows,'single.csv.gz');save(lk,'slots.csv');np.save(D/'hidden.npy',raw)
    (D/'scan_sources.json').write_bytes(js.dumps(refs))
    print('OK',len(iv),len(allrows),len(lk))

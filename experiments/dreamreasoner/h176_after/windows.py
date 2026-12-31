"""Pair aligned blocks, without using outcomes for alignment or truncation."""
from extract import O,save,np,pd
from functools import lru_cache

t=pd.read_csv(O/'pairs.csv.gz')
assert (t.step==t.Astep_check).all() and (t.step==t.Bstep_check).all()
e=pd.read_csv(O/'events.csv.gz')
cols=list(e.columns[4:])
e['gate_edit']=e.gate*e.edit
cols+=['gate_edit']
e=e.fillna(0).sort_values(['key','n'])
ev={k:r[['block','step',*cols]].to_numpy(dtype='i4') for k,r in e.groupby('key')}
empty=np.zeros((0,2+len(cols)),dtype='i4')
with np.load(O/'blocks.npz') as z: raw={k:z[k] for k in z.files}
@lru_cache(None)
def prepare(k):
    x=raw[k]
    y=ev.get(k,empty)
    ix,r=np.divmod(y[:,0]-x[0,0],32)
    assert not r.any() and (ix>=0).all() and (ix<len(x)).all()
    counts=np.zeros((len(x),len(cols)),dtype='i4')
    np.add.at(counts,ix,y[:,2:])
    return x,y,counts

def arm(r,s):
    x,y,v=prepare(getattr(r,s+'key'))
    i=(r.bl-x[0,0])//32
    assert x[i,0]==r.bl
    z=v[i:].copy()
    z[0]-=y[(y[:,0]==r.bl)&(y[:,1]<=r.step),2:].sum(axis=0,dtype='i4')
    assert (z>=0).all()
    # Gate-to-gate windows omit off-gate edits, stored separately for diagnostics.
    yy=y[(y[:,0]>r.bl)|((y[:,0]==r.bl)&(y[:,1]>r.step))]
    return x[i:],z,yy

rows=[]
for r in t.itertuples():
    a,va,ea=arm(r,'A')
    b,vb,eb=arm(r,'B')
    m=min((r.A_size-r.bl)//32,(r.B_size-r.bl)//32,len(a),len(b))-1
    assert m>=0 and np.array_equal(a[:m+1,0],b[:m+1,0])
    # Agreement of the two branches is a separate diagnostic, not a teacher label.
    x=a[1:m+1];y=b[1:m+1]
    assert (x[:,1:33]>=0).all() and (y[:,1:33]>=0).all()
    tok=(x[:,1:33]!=y[:,1:33]).sum(1)
    first=lambda v:v[:,33:]==v[:,33:].min(axis=1,keepdims=True)
    order=(first(x)!=first(y)).any(axis=1)
    def put(window,u,v,lo=None,hi=None):
        d=dict(key=r.key,window=window,common=m)
        if lo is not None:
            d.update(blocks=hi-lo,diff_tokens=tok[lo:hi].sum(),diff_first=order[lo:hi].sum())
        for s,w in [('A',u),('B',v)]:d.update(zip([s+j for j in cols],w.sum(axis=0)))
        d['covered']=int(d['Agate']==d['Aknown'] and d['Bgate']==d['Bknown'])
        rows.append(d)
    put('tail0',va[:1],vb[:1])
    put('own_end',va[1:],vb[1:])
    if m:put('common_end',va[1:m+1],vb[1:m+1],0,m)
    for h in (1,2,4,8,16,32,64,128):
        if m<h:continue
        put('b'+str(h),va[1:h+1],vb[1:h+1],0,h)
        if h>=2:put('late'+str(h),va[1+h//2:1+h],vb[1+h//2:1+h],h//2,h)
    for h in (1,8,32):
        def limit(w):
            j=np.flatnonzero(w[:,2])
            if len(j)>=h:return w[:j[h-1]+1,2:]
        u=limit(ea);v=limit(eb)
        if u is not None and v is not None:put('g'+str(h),u,v)
f=pd.DataFrame(rows)
assert not f.duplicated(['key','window']).any()
for s in 'AB':
    assert (f[s+'P']==f[s+'pure']+f[s+'mixed']).all()
    assert (f[s+'joint']<=f[s+'T']).all()
save(f,'windows')
print(f.merge(t[t.primary],on='key').groupby('window').covered.agg(['size','sum']))

"""Compute observed local changes, lexical proxies, propagation and outcomes. No fitting."""
from common import *
import re,unicodedata
d=pd.read_csv(D/'pairs.csv')
x=np.load(D/'pre.npy')
assert all(sha(v.tobytes())==dig for v,dig in zip(x,d.sha))
v=unit(x)
for i,l in enumerate(layers):
    d[f'cos{l}']=cos(v[:,0,i],v[:,1,i])
    if i:d[f'shift{l}']=d[f'cos{l}']-d[f'cos{layers[i-1]}']
d=d.merge(pd.read_csv(D/'captures.csv'),on='row',validate='1:1')
token=js.loads((D/'tokens.json').read_bytes())
def text(k):return token[str(k)]
def role(k):
    z=text(k).strip()
    if not z:return 'space'
    if any(c.isdigit() for c in z):return 'number'
    if re.search(r'[=<>±+−*/%×^÷≤≥≠\-]|\\(?:frac|sqrt|sum|prod|cdot|times|leq|geq)\b',z):return 'operator'
    if any(c.isalpha() for c in z):return 'letters'
    return 'punct'
def state(z):return dict(zip(z[0],zip(z[1],z[2])))
def committed(path):return {j:t for h,y,p,c,w,q in path for j,t in zip(c,w)}
def diff(x,y):return int(x!=y)
def score_loss(init,after):
    a,p=init;b,q=after
    return (p-q,p-q) if a==b else (p-min(q,1-q),p)
def persistent(x,y):
    runs=lambda v:{tuple(v[i:i+32]) for i in range(len(v)-31)}
    return int(runs(x).isdisjoint(runs(y)))
def norm(z):return re.sub(r'\s+','',unicodedata.normalize('NFKC',z))
blocks=js.loads((D/'block_text.json').read_bytes())
def string(seq):return blocks[','.join(map(str,seq))]
rec=[];third=[];examples=[]
for r,z in zip(d.itertuples(),map(js.loads,gzip.open(D/'snapshot.jsonl.gz')),strict=True):
    assert z['state']==r.state and z['row']==r.row
    l,h=z['L'],z['R'];a,b=r.A,r.B
    ini=state(l[0]);left,right=state(l[1]),state(h[1])
    assert ini==state(h[0]) and len(ini)==r.masks and ini[a]==(r.a0,r.a_p0) and ini[b]==(r.b0,r.b_p0)
    assert l[0][3:5]==[[a],[r.a0]] and h[0][3:5]==[[b],[r.b0]]
    assert set(left)==ini.keys()-{a} and set(right)==ini.keys()-{b}
    A=committed(l);B=committed(h)
    assert A.keys()==B.keys()==ini.keys()
    ac=diff(right[a][0],r.a0);bc=diff(left[b][0],r.b0)
    ar=diff(B[a],r.a0);br=diff(A[b],r.b0)
    al,ah=score_loss(ini[a],right[a]);bl,bh=score_loss(ini[b],left[b])
    assert int(bl-ah>1.e-10)-int(bh-al< -1.e-10)==r.bound
    other=sorted(ini.keys()-{a,b})
    for j in other:
        third.append(dict(row=r.row,pos=j,distA=abs(j-a),distB=abs(j-b),init=ini[j][0],p0=ini[j][1],afterA=left[j][0],afterB=right[j][0],
                          pA=left[j][1],pB=right[j][1],finalA=A[j],finalB=B[j],shock=diff(left[j][0],right[j][0]),third=diff(A[j],B[j])))
    shock=sum(left[j][0]!=right[j][0] for j in other);changed=sum(A[j]!=B[j] for j in other)
    off=r.bl-max(0,r.bl-32)
    xx,yy=z['x'][off:off+32],z['y'][off:off+32]
    assert all(xx[j]==A[j] and yy[j]==B[j] for j in ini)
    X,Y=z['x'][off+32:],z['y'][off+32:]
    response=['neither','b','a','both'][ac*2+bc]
    delta=z['goldB']-z['goldA'] if z['goldA'] is not None else np.nan
    qa,qb=role(r.a0),role(r.b0)
    lexical=int(any(q in ('number','operator') for q in (qa,qb)))
    def label(j):return repr(text(j))
    shape='same_ids' if xx==yy else 'spacing_or_segmentation' if norm(string(xx))==norm(string(yy)) else 'content_diff'
    extra={k:z[k] for k in ['left','right','srcA','srcB','ln','rn','free','aligned','complete','goldA','goldB']}
    example=dict(row=r.row,uid=r.uid,mode=r.mode,kind=r.kind,block=r.bl,step=r.step,a=a,b=b,initial_a=label(r.a0),initial_b=label(r.b0),
                 next_a=label(right[a][0]),next_b=label(left[b][0]),committed_a=label(B[a]),committed_b=label(A[b]),block_A=string(xx),block_B=string(yy),shape=shape,response=response,delta=delta)
    examples.append(example)
    rec.append(dict(**extra,roleA=qa,roleB=qb,numeric_op=lexical,same_role=int(qa==qb),same_token=int(r.a0==r.b0),distance=abs(a-b),
        adjacent=int(abs(a-b)==1),gap=r.a_p0-r.b_p0,known=int(r.bound!=0),a_changed=ac,b_changed=bc,response=response,both=ac*bc,one=ac^bc,
        a_rev=ar,b_rev=br,rev_both=ar*br,rev_any=max(ar,br),a_lo=al,a_hi=ah,b_lo=bl,b_hi=bh,other=len(other),shock_n=shock,third_n=changed,
        shock=float(shock>0) if other else np.nan,third=float(changed>0) if other else np.nan,
        shock_rate=shock/len(other) if other else np.nan,third_rate=changed/len(other) if other else np.nan,
        shape=shape,local=int(xx!=yy),content=int(shape=='content_diff'),available=min(len(X),len(Y)),
        persist128=persistent(X,Y) if min(len(X),len(Y))>=128 else np.nan,
        no_followup=z['free']>=128 and min(len(X),len(Y))>=128,
        delta=delta,flip=abs(delta),fixed=float(delta==1) if np.isfinite(delta) else np.nan,spoiled=float(delta==-1) if np.isfinite(delta) else np.nan))
out=pd.concat([d,pd.DataFrame(rec)],axis=1)
assert len(out)==745 and out.state.is_unique
old=pd.read_csv(D/'check_old.csv')
for col in old.columns:
    if col in ['state','same_history','single']:continue
    a=out.set_index('state').loc[old.state,col].to_numpy(dtype=float)
    assert np.allclose(a,old[col].to_numpy(float),equal_nan=True),col
out['single_old']=out.state.map(old.set_index('state').single)
save(out,'events.csv');save(third,'other_positions.csv.gz');save(examples,'readable.csv')
print(out.groupby(['origin','response']).agg(n=('row','size'),graded=('delta','count'),windows=('persist128','count'),other=('other','sum')))
print(out.shape, len(third))

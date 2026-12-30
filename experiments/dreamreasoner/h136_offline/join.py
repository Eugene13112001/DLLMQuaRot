"""Recheck intervention labels and link only snapshots available at choice time."""
from scan import *
x=read(135,'timing.csv')
control=read(135,'controlled.csv')
links=read(129,'links.csv.gz')
h=read(133,'events.csv')
l=links[links.linked][['id','key','n','aligned','rank_a','rank_b']].copy()
new=h[h.origin=='H131'][['row','key','n']].copy()
new['id']=4000+new.row;new['rank_a']=0;new['rank_b']=1;new['aligned']=True
l=pd.concat([l,new.drop(columns='row')],ignore_index=True)
g=x.merge(l,on='id',validate='1:1')
t0=g.drop_duplicates('state').set_index('state')
q=x[x.source=='H94'].copy()
assert not q.state.duplicated().any()
z=zipfile.ZipFile(Z);ctrl=zipfile.ZipFile(P/'h123a.zip')
raw=list(map(js.loads,gzip.open(src(135,'control.jsonl.gz'))))
def path(blob,n):
    out={};last=[];p=hashlib.sha256()
    for i,line in enumerate(gzip.decompress(blob).splitlines(),1):
        u=js.loads(line)
        if type(u)==list:bl,st,q,_,c,h,t,v=u[:8];w=None
        else:
            bl,st,q,c,h,t,v=(u[k] for k in ['block','step','q','chosen','hidden','tokens','probs'])
            w=u.get('written',u.get('committed_tokens'))
        if w is None:w=[t[h.index(j)] for j in c]
        if i==n:
            p.update(js.dumps([bl,st,q,h,t,v,[],[]]))
            return p.hexdigest(),out,[bl,st,q,h,t,v]
        p.update(js.dumps([bl,st,q,h,t,v,c,w]))
        for j,k in zip(c,w):out[bl+j]=k
    raise ValueError(n)
audit=[]
for r in q.itertuples():
    if r.state not in t0.index:
        audit.append(dict(id=r.id,mapped=0));continue
    a=t0.loc[r.state]
    b=z.read(U+a.key+'/trace.jsonl.gz')
    pp,output,state=path(b,int(a.n))
    ap=next(i for i in raw if i['id']==r.id and i['arm']=='A')
    j=ctrl.read('results/'+r.fid+'_A/trace.jsonl.gz')
    assert sha(j)==ap['sha']
    fork=next(v['n'] for v in js.loads(ctrl.read('plan.json'))['plan'] if v['fid']==r.fid)
    ph,seq,s=path(j,fork)
    assert ph==ap['prefix']
    audit.append(dict(id=r.id,key=a.key,n=a.n,mapped=1,same_path=int(pp==ph),same_tokens=int(output==seq),same_state=int(state==s),snapshot=pp,reference=ph))
save(audit,'control_alignment.csv')
print(pd.DataFrame(audit).groupby(['mapped','same_tokens','same_state','same_path'],dropna=False).size(),flush=True)
sl=pd.read_csv(D/'slots.csv')
g[['n','rank_a','rank_b']]=g[['n','rank_a','rank_b']].astype(int)
g=g.merge(sl,on=['uid','key','n','mode','bl','step','A','B'],suffixes=['','_slot'],validate='m:1')
assert len(g)==1465 and g.slot.nunique()==841
assert (g.kind==g.kind_slot).all() and (g.state==g.current).all() and (g.a_initial==g.a0).all() and (g.b_initial==g.b0).all()
assert g.groupby('state').slot.nunique().max()==1
a=pd.DataFrame(audit).merge(control,on='id',validate='1:1').merge(q[['id','state']],on='id').merge(g[['state','slot']].drop_duplicates(),on='state',how='left')
save(a,'controls.csv')
paths={i:(L,R) for i,L,R in map(js.loads,gzip.open(src(135,'blocks.jsonl.gz')))}
y=[]
for r in g.itertuples():
    L,R=paths[r.id]
    h,t,p=L[0][:3]
    assert L[0][:3]==R[0][:3]
    u,v=h.index(r.A),h.index(r.B)
    assert (t[u],t[v])==(r.a0,r.b0)
    y.append(dict(pa=p[u],pb=p[v],gap=p[u]-p[v],mean=np.mean(p),std=np.std(p),masks=len(h),dist=abs(r.A-r.B),same_token=int(r.a0==r.b0),depth=np.log1p(r.bl)))
g=pd.concat([g,pd.DataFrame(y)],axis=1)
assert len(g[g.main==1])==636
save(g,'pairs.csv.gz')
save(x[['id','uid','mode','source','kind','main','delta']].assign(linked=x.id.isin(g.id)),'coverage.csv')
(D/'pair_sources.json').write_bytes(js.dumps(refs))
print(g[g.main==1].groupby(['mode','kind']).outcome.value_counts().unstack())
print('linked',len(g),'main',g.main.sum(),'wide',g.wide.sum())

"""H128: two directions of influence at the same fork. Run from repository root."""
import hashlib, gzip, json, zipfile, sys, platform
from pathlib import Path
import numpy as np, pandas as pd, orjson, scipy
from scipy.stats import rankdata
D=Path('out/h128_offline')
D.mkdir(parents=True,exist_ok=True)
H=Path('out/h127_offline')
inputs={}
def check(f,digest):
    digest0=hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest0==digest,f
    inputs[f.name]=digest0
    return f
def read(root,name):
    dig={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text().splitlines()}
    return check(root/name,dig[name])
def data(f):return pd.read_csv(read(H,f),low_memory=False)
def save(x,f):
    pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
x=data('forks.csv.gz').merge(data('two_risks.csv')[['id','side_score','risk_b_proxy']],on='id',validate='1:1')
allrows=data('all_contrasts.csv.gz')
bfile=read(Path('out/h123_offline'),'input/blocks.jsonl.gz')
blocks={(r['key'],r['n']):r['steps'] for r in map(orjson.loads,gzip.open(bfile))}
assert len(x)==3401 and len(allrows)==3586
def response(path,pos):
    vals=[]
    for h,t,p,c,w,q in path:
        j=h.index(pos)
        vals.append((t[j],p[j]))
        if pos in c:
            assert w[c.index(pos)]==t[j]
            break
    assert pos in c and len(vals)>1
    t0,p0=vals[0];t1,p1=vals[1]
    changed=int(t1!=t0)
    # Envelope for probability of the old token, conditional on recorded top-1.
    low=0 if changed else p1
    high=min(p1,1-p1) if changed else p1
    assert 0<=low<=high<=1
    return dict(p0=p0,p1=p1,initial=t0,next_token=t1,changed=changed,delay=len(vals)-1,
        final=vals[-1][0],rev=int(vals[-1][0]!=t0),loss_min=p0-high,loss_max=p0-low,
        top_loss=p0-p1,ever=int(any(t!=t0 for t,p in vals)),turns=sum(u[0]!=v[0] for u,v in zip(vals,vals[1:])),
        trajectory=json.dumps(vals,separators=(',',':')))
def measure(r):
    l=blocks[r.left,r.ln];h=blocks[r.right,r.rn]
    assert l[0][:3]==h[0][:3] and l[0][3]==[r.A] and h[0][3]==[r.B]
    a=response(h,r.A);b=response(l,r.B)
    assert (a['rev'],b['rev'],a['changed'],b['changed'])==(r.ra,r.rb,r.next_a,r.next_b)
    assert (a['delay'],b['delay'])==(r.wait_a,r.wait_b)
    assert (a['final'],b['final'])==(r.a1,r.b1)
    lo=b['loss_min']-a['loss_max'];hi=b['loss_max']-a['loss_min']
    return dict(**{'a_'+k:v for k,v in a.items()},**{'b_'+k:v for k,v in b.items()},
        loss_lo=lo,loss_hi=hi,bound=int(lo>1e-10)-int(hi< -1e-10),
        immediate=b['changed']-a['changed'],peak=b['top_loss']-a['top_loss'],
        commit=b['rev']-a['rev'],flow=str(a['changed'])+str(b['changed']))
x=pd.concat([x,pd.DataFrame([measure(r) for r in x.itertuples()])],axis=1).copy()
assert np.allclose(x.a_p0-x.b_p0,x.gap)
x['response']=x.flow.map({'01':'b_only','10':'a_only','11':'both','00':'neither'})
x['any_response']=(x.immediate!=0).astype(int)
x['resolved']=np.sign(x.immediate)*x.commit
x['utility']=x.delta*x.immediate
x['score_net']=x.delta*x.bound
x['both_pending']=(x.a_delay>1)&(x.b_delay>1)
x['gain']=x.delta.eq(1).astype(int)
x['side']=x.commit.eq(1).astype(int)
x['only_next']=x.immediate.eq(1).astype(int)
x['immediate_multi']=x.next_a+x.next_b
print('Recomputed',len(x),'direct contrasts',x.source.value_counts().to_dict(),flush=True)
# H123-A repaired prefixes. Check common pre-fork histories and first responses in all arms.
f=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/h123a.zip'
check(f,json.loads(read(H,'checks.json').read_text())['h123a_sha256'])
ref=x[x.source=='H94'].set_index('fid')
rows=[]
with zipfile.ZipFile(f) as z:
    for s in z.read('SHA256.txt').decode().splitlines():assert hashlib.sha256(z.read(s[66:])).hexdigest()==s[:64]
    for j in json.loads(z.read('plan.json'))['plan']:
        fid=j['fid'];r=ref.loc[fid];prefix=set()
        assert (r.A,r.B)==(j['A'],j['B'])
        for arm in 'ABCE':
            k=f'results/{fid}_{arm}/'
            path=blocks[r.left,r.ln] if arm in 'AE' else blocks[r.right,r.rn]
            dig=hashlib.sha256()
            for n,line in enumerate(gzip.decompress(z.read(k+'trace.jsonl.gz')).splitlines(),1):
                u=orjson.loads(line)
                if isinstance(u,list):bl,st,q,_,c,h,t,p=u[:8]
                else:bl,st,q,c,h,t,p=(u[key] for key in ['block','step','q','chosen','hidden','tokens','probs'])
                if n<=j['n']:dig.update(orjson.dumps([bl,st,q,h,t,p,c if n<j['n'] else []]))
                if n==j['n']:assert [h,t,p,c]==path[0][:4]
                if n==j['n']+1:
                    assert [h,t,p]==path[1][:3]
                    break
            assert n==j['n']+1
            prefix.add(dig.hexdigest())
            rows.append(dict(fid=fid,arm=arm,prefix=dig.hexdigest(),next_equal=True))
        assert len(prefix)==1
save(rows,'controlled_audit.csv')
cf=x[x.source=='H94'].merge(data('four_arms.csv')[['fid','A','B','C','E','B-C','C-E','E-A','forced_C','forced_E','eos_A','eos_B','eos_C','eos_E']],on='fid',suffixes=['_pos',''],validate='1:1')
assert len(cf)==37 and cf.goldA.eq(cf.A).all() and cf.goldB.eq(cf.B).all()
cf['token_component']=cf['B-C']+cf['E-A']
cf['fixed_order_component']=cf['C-E']
assert cf.delta.eq(cf.token_component+cf.fixed_order_component).all()
save(cf,'controlled.csv')
save(x,'responses.csv.gz')
force=allrows[~allrows.id.isin(x.id)].merge(cf[['fid','immediate','bound','response']],on='fid',validate='m:1')
assert len(force)==185
save(force,'forced_contrasts.csv.gz')
hist=x[x.source=='historical']
main=hist[hist.primary&hist.delta.notna()]
best=hist.dropna(subset=['delta']).sort_values(['primary','exact','single','clean','id'],ascending=[False,False,False,False,True]).drop_duplicates('fid')
assert len(main)==1308 and main.fid.is_unique and main.local_leader_A.all() and len(best)==1333
print('Main by response\n',pd.crosstab(main.response,main.delta),'\nControlled\n',pd.crosstab(cf.response,cf.delta))

def group(g):
    yield 'all','all',g
    for k,z in g.groupby('kind'):yield 'all',k,z
    for q,z in g.groupby('mode'):
        yield q,'all',z
        for k,r in z.groupby('kind'):yield q,k,r
def desc(z):
    obs=z[z.delta.notna()]
    return dict(n=len(z),tasks=z.uid.nunique(),unique=z.fid.nunique(),graded=len(obs),exact=z.exact.sum(),
        only_a=(z.commit==-1).sum(),only_b=(z.commit==1).sum(),both_revised=(z.ra*z.rb).sum(),unchanged=((z.ra+z.rb)==0).sum(),
        a_response=z.next_a.sum(),b_response=z.next_b.sum(),a_revised=z.ra.sum(),b_revised=z.rb.sum(),
        third=z.third.sum(),persistent=z.persist128.sum(),observable=z.persist128.count(),pending=z.both_pending.sum(),
        gain=(obs.delta==1).sum(),harm=(obs.delta==-1).sum(),tie=(obs.delta==0).sum(),net=obs.delta.sum(),mean_delta=obs.delta.mean())
samples={'primary':main,'exact':main[main.exact],'same_block_history':main[main.same_history==1],
    'only_leader_b_BF':main[main.ref=='B'],'both_pending':main[main.both_pending],
    'both_pending_exact':main[main.exact&main.both_pending],'exact_single':main[main.exact&main.single.eq(1)],
    'no_followup':main[main.no_followup],'clean':main[main.clean==1],
    'first_per_output_pair':main.sort_values(['bl','ix','id']).drop_duplicates(['left','right']),
    'best':best,'outside_cf_tasks':main[~main.uid.isin(cf.uid)],'historical_all':hist,
    'H104':x[x.source=='H104'],'H123A':cf,'secondary':x[x.source=='secondary'],
    'ungraded':hist[hist.delta.isna()],'both_unchanged_next':main[main.response=='neither']}
cover=[];detail=[];sample_ids=[]
for tag,v in samples.items():
    sample_ids.extend(dict(sample=tag,id=i) for i in v.id)
    for q,k,g in group(v):
        keys=dict(sample=tag,q=q,kind=k)
        cover.append(dict(**keys,**desc(g)))
        for var in ['response','bound']:
            for level,l in g.groupby(var):
                detail.append(dict(**keys,metric=var,level=level,**desc(l)))
save(cover,'coverage.csv');save(detail,'breakdown.csv');save(sample_ids,'sample_ids.csv.gz')
save(main.groupby(['mode','kind','policy_left','policy_right','response','bound','outcome'],dropna=False).size().reset_index(name='n'),'policies.csv')
save([dict(q=q,kind=k,metric=v,level=level,A=l.A.sum(),B=l.B.sum(),C=l.C.sum(),E=l.E.sum(),
         BC=l['B-C'].sum(),CE=l['C-E'].sum(),EA=l['E-A'].sum(),**desc(l))
      for q,k,g in group(cf) for v in ['response','bound'] for level,l in g.groupby(v)],'controlled_summary.csv')
rep=hist.dropna(subset=['delta']).groupby('fid').agg(uid=('uid','first'),mode=('mode','first'),kind=('kind','first'),n=('id','size'),response_types=('response','nunique'),bounds=('bound','nunique'),distinct_outcomes=('delta','nunique'),lo=('delta','min'),hi=('delta','max')).reset_index()
save(rep,'repeats.csv')
# Cluster bootstrap for AUC of a pre-specified directional signal or positive-vs-negative mean.
# Joint quantizer observations share one weight per task. Conditional on the fixed traces.
rng=np.random.default_rng(12801)
def stats(g,var,target,sim):
    z=g.copy()
    if target=='commit_side':z=z[z.commit!=0];y=z.side
    if target=='grade_side':z=z[z.any_flip==1];y=z.gain
    if target=='grade_delta':z=z[(z[var]!=0)&z.delta.notna()];y=z[var].gt(0)
    s=z[var].values
    uid,j=np.unique(z.uid,return_inverse=True)
    y=y.to_numpy(bool)
    n=len(uid)
    res=dict(n=len(y),tasks=n,positive=sum(y),negative=sum(~y))
    if not y.any() or y.all():return res
    ny=np.bincount(j[y],minlength=n);nn=np.bincount(j[~y],minlength=n)
    if target!='grade_delta':
        comp=s[y,None]-s[~y][None,:]
        mat=np.zeros((n,n))
        np.add.at(mat,(j[y,None],j[~y][None,:]),(comp>0)+.5*(comp==0))
        v=mat.sum()/(ny.sum()*nn.sum());null=.5
        assert np.isclose(v,(rankdata(s)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
        influence=(mat.sum(1)+mat.sum(0))/(ny.sum()*nn.sum())-v*(ny/ny.sum()+nn/nn.sum())
    else:
        a=np.bincount(j[y],weights=z.delta.values[y],minlength=n)
        b=np.bincount(j[~y],weights=z.delta.values[~y],minlength=n)
        av=a.sum()/ny.sum();bv=b.sum()/nn.sum()
        v=av-bv;null=0
        influence=(a-ny*av)/ny.sum()-(b-nn*bv)/nn.sum()
    res.update(estimate=v,task_pos=sum(ny>0),task_neg=sum(nn>0))
    if not sim or n<10 or min(sum(ny>0),sum(nn>0))<5:return res
    boots=[]
    for _ in range(10):
        w=rng.multinomial(n,np.ones(n)/n,size=sim//10).astype(float)
        valid=((w@ny)>0)&((w@nn)>0)
        w=w[valid]
        if target!='grade_delta':dist=((w@mat)*w).sum(1)/((w@ny)*(w@nn))
        else:dist=(w@a)/(w@ny)-(w@b)/(w@nn)
        boots.extend(dist)
    lo,hi=np.quantile(boots,[.025,.975])
    res.update(lo=lo,hi=hi,valid=len(boots))
    if np.count_nonzero(abs(influence)>1e-10)>=8 and np.std(boots)>1e-9:
        res['p']=(1+sum(abs(np.array(boots)-v)>=abs(v-null)-1e-10))/(1+len(boots))
    return res
tests=[]
for tag,g in samples.items():
    if tag in ['historical_all','ungraded','secondary']:continue
    for q,k,z in group(g):
        if k=='unknown':continue
        run=20000 if tag=='primary' and q=='all' else 5000 if (q==k=='all' or tag=='primary') else 0
        for var in ['immediate','bound','peak','side_score']:
            for target in ['commit_side','grade_side','grade_delta']:
                if var in ['peak','side_score'] and target=='grade_delta':continue
                if tag=='H104' and target!='commit_side':continue
                tests.append(dict(sample=tag,q=q,kind=k,metric=var,target=target,**stats(z,var,target,run)))
t=pd.DataFrame(tests)
core=t[(t['sample']=='primary')&(t.q=='all')&t.metric.isin(['immediate','bound'])].sort_values('p')
assert len(core)==18
t.loc[core.index,'holm18']=np.minimum(1,np.maximum.accumulate(core.p.fillna(1)*np.arange(18,0,-1))).where(core.p.notna())
save(t,'stats.csv');save(t.loc[core.index],'tests.csv')
# Threshold sensitivity. Treat ties and overlapping intervals as unresolved.
sens=[]
for scope in ['primary','exact','both_pending','H123A','first_per_output_pair','only_leader_b_BF']:
    for eps in [0,.005,.01,.02,.05]:
        g=samples[scope]
        for q,k,z in group(g):
            b=(z.loss_lo>eps+1e-10).astype(int)-(z.loss_hi< -eps-1e-10).astype(int)
            for i,l in z.groupby(b):sens.append(dict(sample=scope,q=q,kind=k,epsilon=eps,direction=i,**desc(l)))
save(sens,'sensitivity.csv')
(D/'checks.json').write_text(json.dumps(dict(inputs=inputs,python=platform.python_version(),scipy=scipy.__version__,pandas=pd.__version__,numpy=np.__version__,orjson=orjson.__version__,seed=12801,comparisons=len(allrows),direct=len(x),controlled_arms=len(rows),primary=len(main),tasks=main.uid.nunique(),bootstrap=20000),indent=2))
print('H128',len(detail),'slices',len(t),'metrics')

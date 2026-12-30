"""Paired, task-clustered inference. All tests are exploratory. No fitted predictors."""
from common import *
import platform,scipy,tokenizers

d=pd.read_csv(D/'events.csv')
d['bench']=d.uid.str.split('/').str[0]
d['near']=np.select([d.distance==1,d.distance<=3,d.distance<=7],['1','2-3','4-7'],'8+')
d['uid_n']=d.groupby(['uid','mode']).row.transform('size')
N=20000
uids=sorted(d.uid.unique());seed=133071
w=np.random.default_rng(seed).multinomial(len(uids),np.full(len(uids),1/len(uids)),N).astype('f')
def holm(t,col,out):
    z=t[col].fillna(1).sort_values()
    t.loc[z.index,out]=np.minimum(1,np.maximum.accumulate(z.to_numpy()*np.arange(len(z),0,-1)))
    t.loc[t[col].isna(),out]=np.nan
def summarize(x):
    v=dict(n=len(x),tasks=x.uid.nunique(),signed=x.known.sum(),both_n=x.both.sum(),both_rate=x.both.mean(),close=x.adjacent.mean(),
        one=x.one.sum(),rev_both=x.rev_both.sum(),local=x.local.sum(),others=x.other.sum(),other_eligible=x.shock.notna().sum(),
        shock_rate=x.shock_rate.mean(),third_rate=x.third_rate.mean(),third_any=x.third.mean(),windows=x.persist128.count(),divergent=x.persist128.sum(),
        persist=x.persist128.mean(),graded=x.delta.count(),graded_tasks=x.dropna(subset=['delta']).uid.nunique(),
        fixed=x.fixed.sum(),spoiled=x.spoiled.sum(),net=x.delta.mean(),flip=x.flip.mean(),nonzero_tasks=x[x.flip==1].uid.nunique())
    for name in ['gap','distance','masks','cos8','cos17','cos26','cos35','shift17','shift26','shift35']:
        v[name]=x[name].median()
    return v
def family(x):
    for q in ['both','Q','K']:
        g=x if q=='both' else x[x['mode']==q]
        for k in ['All','Pure','Mixed']:
            a=g if k=='All' else g[g.kind==k]
            if len(a):yield q,k,a
def split(x):
    return x[x.response=='both'],x[x.response=='neither']
raw=[];matched=[];stats=[];saved=[]
def compare(g,j,k,q,description,name,field,subsets=None,match=None,primary=False):
    a,b=split(g) if subsets is None else subsets
    a=a.dropna(subset=[field]);b=b.dropna(subset=[field])
    label=dict(scope=j,kind=k,mode=q,test=name,contrast=description,feature=field,primary=primary)
    if match:
        p=a.groupby(match)[field].mean().rename('first').to_frame().join(b.groupby(match)[field].mean().rename('second'),how='inner').reset_index()
        p['diff']=p['first']-p['second']
        if len(p):
            matched.extend([dict(**r,experiment=name,group_kind=k,group_mode=q,scope=j) for r in p.to_dict('records')])
        a=p.groupby('uid')['first'].mean().rename(field).reset_index()
        b=p.groupby('uid')['second'].mean().rename(field).reset_index()
    def agg(t):
        m=t.groupby('uid')[field].agg(['sum','size']).reindex(uids,fill_value=0)
        return m.to_numpy(float)
    obs=np.column_stack([agg(a),agg(b)])
    x,y=a[field].mean(),b[field].mean();est=x-y
    support=min(a.uid.nunique(),b.uid.nunique())
    rec=dict(**label,n1=len(a),n0=len(b),t1=a.uid.nunique(),t0=b.uid.nunique(),first=x,second=y,diff=est,
             support=support,matched_cells=len(p) if match else np.nan,lo=np.nan,hi=np.nan,p=np.nan,valid=0)
    if support>=10:
        mat=w@obs
        valid=(mat[:,1]>0)&(mat[:,3]>0)
        v=mat[valid];dx=v[:,0]/v[:,1]-v[:,2]/v[:,3]
        if len(dx)>=.98*N and np.std(dx)>1.e-10:
            rec['lo'],rec['hi']=np.quantile(dx,[.025,.975])
            rec['valid']=len(dx);rec['p']=(1+(abs(dx-est)>=abs(est)-1e-12).sum())/(1+len(dx))
            rec['slot']=len(saved);saved.append(np.where(valid,mat[:,0]/np.maximum(mat[:,1],1)-mat[:,2]/np.maximum(mat[:,3],1),np.nan))
    stats.append(rec)
def analyze(g,j,k,q,main):
    A,B=split(g);main=main and q=='both'
    def add(n,f,sub=None,match=None,desc='both - neither',pri=True):
        compare(g,j,k,q,desc,n,f,sub,match,primary=main and pri)
    for l in layers:
        add('A'+str(l),'cos'+str(l),match=['uid','mode','kind','adjacent'])
        add('raw'+str(l),'cos'+str(l),pri=False)
    add('B','both',(g[g.numeric_op==1],g[g.numeric_op==0]),desc='digit/operator - other')
    add('C','both',(g[g.adjacent==1],g[g.adjacent==0]),desc='adjacent - apart')
    add('D1','shock_rate');add('D2','third_rate');add('E','persist128');add('F1','flip');add('F2','delta')
    add('F3','delta',(g[g.response=='b'],g[g.response=='a']),desc='b only - a only',pri=False)
    add('F4','delta',(g[g.bound==1],g[g.bound==-1]),desc='positive loss sign - negative',pri=False)
    add('F5','delta',(g[g.persist128==1],g[g.persist128==0]),desc='diverge - common run',pri=False)
    if q=='both':
        u=(g[g['mode']=='Q'],g[g['mode']=='K'])
        add('G','both',u,['uid','kind'],'QuMix - dLLM-KVQ')
        for f in ['delta','flip','persist128','third_rate']:
            add('G_'+f,f,u,['uid','kind'],'QuMix - dLLM-KVQ',False)
    for f in ['third_rate','persist128','flip','delta']:
        add('matched_'+f,f,match=['uid','mode','kind'],pri=False)
for q,k,g in family(d):
    analyze(g,'all',k,q,True)
    raw.append(dict(mode=q,kind=k,response='all',**summarize(g)))
    for v,h in g.groupby('response'):raw.append(dict(mode=q,kind=k,response=v,**summarize(h)))
for j,x in [('through128',d[d.no_followup]),('aligned',d[d.aligned]),('complete',d[d.complete]),('H130',d[d.origin=='H130']),('H131',d[d.origin=='H131']),
            ('first',d.sort_values(['bl','step','row']).drop_duplicates(['uid','mode'])),('clean_block',d[d.free>=0])]:
    for q,k,g in family(x):
        if q=='both':
            analyze(g,j,k,q,False)
            for v,h in g.groupby('response'):raw.append(dict(mode=q,kind=k,response=v,subset=j,**summarize(h)))
s=pd.DataFrame(stats);p=s[s.primary].copy();assert len(p)==36
holm(p,'p','holm36')
for k,m in p.groupby('kind'):
    q=m.copy();holm(q,'p','holm12');p.loc[q.index,'holm12']=q.holm12
s['holm36']=p.holm36;s['holm12']=p.holm12
save(p,'primary.csv');save(s,'contrasts.csv');save(matched,'matched.csv.gz')
np.savez_compressed(D/'bootstrap.npz',uid=np.array(uids),weights=w.astype('i2'),diffs=np.array(saved),seed=seed)
tab=pd.DataFrame(raw).fillna({'subset':'all'});save(tab,'summary.csv')
for name,cols in [('distance',['near']),('tokens',['roleA','roleB']),('markers',['numeric_op']),('bench',['bench']),('block',['shape']),('by_task',['uid','mode'])]:
    rows=[]
    for q,k,g in family(d):
        if name=='by_task' and (q!='both' or k!='All'):continue
        for key,h in g.groupby(cols[0] if len(cols)==1 else cols):
            rows.append(dict(group_mode=q,group_kind=k,**dict(zip(cols,(key,) if len(cols)==1 else key)),**summarize(h)))
    save(rows,name+'.csv')
out=[]
for q,k,g in family(d):
    for group,z in g.groupby('response'):
        u=z.dropna(subset=['delta']);n=int(u.flip.sum());win=int(u.fixed.sum())
        out.append(dict(mode=q,kind=k,response=group,graded=len(u),tasks=u.uid.nunique(),fixed=win,spoiled=n-win,net=win*2-n,
           distinct_change_tasks=u[u.flip==1].uid.nunique(),all_delta=u.delta.mean()))
save(out,'outcomes.csv')
motion=pd.read_csv(D/'motion.csv.gz').merge(d[['row','uid','mode','kind','response']],on='row',validate='m:1')
save(motion.groupby(['mode','kind','role','change']).agg(n=('pos','size'),pairs=('row','nunique'),tasks=('uid','nunique'),**{f'cos_dist{l}':(f'drift{l}','median') for l in layers}).reset_index(),'motion_summary.csv')
(D/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,tokenizers=tokenizers.__version__,orjson=js.__version__,numpy=np.__version__,pandas=pd.__version__,seed=seed,reps=N),indent=2))
print(p[['kind','test','n1','n0','diff','lo','hi','p','holm36']].round(5).to_string(index=False))

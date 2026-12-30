"""State- and generation-level budgets. No GPU runtime is invoked."""
from pathlib import Path
import pandas as pd,orjson as js,gzip,hashlib
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/(n+'.csv'),low_memory=False)
def save(t,n):pd.DataFrame(t).to_csv(D/(n+'.csv'),index=False,lineterminator='\n')
def sig(x):return hashlib.sha256(js.dumps(x)).hexdigest()
s=read('states').query("stage=='include'").set_index('sid')
v=read('roles_raw').query("stage=='include'").copy()
iv=read('inventory').set_index('key')
cv=read('coverage').set_index('key')
ev=read('evidence')
programs=js.loads(gzip.decompress((D/'programs.json.gz').read_bytes()))
a=s[s.group=='original'];b=s[s.group=='shifted']
def choose(t):
    # Choose only from complete single-position H200 traces, independent of answers and +2.
    eligible=t.groupby(['kind','uid'])['mode'].nunique().eq(2)
    draw=lambda k:hashlib.sha256(('H139|'+k).encode()).hexdigest()
    ids=[];seen=set()
    for kind in ['Mixed','Pure']:
        pool=[uid for (k,uid),ok in eligible.items() if k==kind and ok and uid not in seen]
        for uid in sorted(pool,key=draw)[:12]:
            seen.add(uid)
            for m in 'QK':
                d=t[(t.uid==uid)&(t.kind==kind)&(t['mode']==m)]
                ids.append(min(d.index,key=draw))
    return t.loc[ids]
h=a.query("platform=='H200' and complete_source==1 and native_count==1")
pilot=choose(h)
save(pilot.reset_index(),'pilot')
parts={'original':a,'H200':a[a.platform=='H200'],'PPU':a[a.platform=='PPU'],'single':a[a.native_count==1],
       'single_complete_H200':h,'primary':a[a.main==1],'aligned':a[a.aligned==1],'strict':h.query('main==1 and aligned==1'),
       'primary_846_wait':a.loc[a.index.intersection(pd.read_csv(D/'at_plus1.csv.gz').query('main==1 and now==0').key1)],
       'complete':a[a.complete_source==1],'shared_tasks':a[a.groupby('uid')['mode'].transform('nunique')==2],
       'paired_kind':a[a.groupby(['kind','uid'])['mode'].transform('nunique')==2],
       'shifted':b,'shifted_same_competitor':b[b.competitor==b.observed_other],
       'union_original_first':s[~s.reset_index().duplicated(['node','pos']).values],
       'pilot':pilot,'shifted_ready':b.dropna(subset=['A_src','B_src','C_src'])}
for bench,t in a.groupby('bench'):parts['bench_'+bench]=t
for name,t in parts.items():s['in_'+name]=s.index.isin(t.index).astype(int)
save(s.reset_index(),'selection')
# Every repeated schedule must also have an identical observed prefix at the earlier decision.
refs=set(zip(ev.sid,ev.key));links=[];jobs=[]
for job,d in v.groupby('job',sort=True):
    assert d.conditional.nunique()==1 and d.existing.isna().nunique()==1
    assert sig(programs[job])==job
    g=d.sort_values(['n','sid','role'],ascending=[False,True,True])
    leader=g.iloc[0];source=s.at[leader.sid,'representative']
    assert len(set(d.existing.dropna().map(cv.path)))<=1
    for z in g.itertuples():
        assert (z.sid,source) in refs
        if z.n==leader.n:assert z.node==leader.node
    base=s.loc[leader.sid]
    state='reuse' if pd.notna(leader.existing) else 'conditional' if leader.conditional else 'run'
    dep=s.at[leader.sid,'B_job'] if state=='conditional' else ''
    jobs.append(dict(job=job,platform=base.platform,uid=base.uid,mode=base['mode'],kinds='+'.join(sorted(set(g.kind))),
        groups='+'.join(sorted(set(g.group))),n_roles=len(g),status=state,lead_sid=leader.sid,role=leader.role,
        prefix=source,n=leader.n,prefix_sha=base.prefix_sha,trace_sha=base.trace_sha,reuse=leader.existing,
        reused_sha=iv.at[leader.existing,'sha'] if pd.notna(leader.existing) else '',depends=dep,
        trigger_token=int(base.token) if dep else '',program=js.dumps(programs[job][-1]).decode()))
jobs=pd.DataFrame(jobs).set_index('job')
assert set(jobs.depends)-{''}<=set(jobs[jobs.status=='run'].index)
save(jobs.reset_index(),'jobs')
v['status']=v.job.map(jobs.status);v['depends']=v.job.map(jobs.depends)
save(v,'roles')
def totals(scope,d,m,k):
    st=s.loc[d.sid.unique()];u=d.drop_duplicates('job')
    r=dict(scope=scope,mode=m,kind=k,states=len(st),tasks=st.uid.nunique(),roles=len(d),ready_roles=d.existing.notna().sum(),
           ready_ABC=st[['A_src','B_src','C_src']].notna().all(axis=1).sum(),distinct_ready=(u.status=='reuse').sum(),
           new_min=(u.status=='run').sum(),conditional=(u.status=='conditional').sum(),new_max=(u.status!='reuse').sum(),
           known_equal=st.relation.eq('same').sum(),known_different=st.relation.eq('different').sum(),
           unknown=st.relation.eq('unknown').sum())
    for arm in 'ABC':
        z=d[d.role==arm];ix=z.drop_duplicates('job')
        r[arm+'_reused']=z.existing.notna().sum();r[arm+'_distinct_reused']=ix.existing.notna().sum()
        r[arm+'_unique_new_alone']=(ix.status!='reuse').sum()
        r[arm+'_incremental']=len(set(ix[ix.status=='run'].job)-set(d[d.role<arm].job))
    assert r['new_min']==sum(r[i+'_incremental'] for i in 'ABC')
    assert len(st)*3==len(d) and r['unknown']==r['conditional']
    return r
rows=[]
for name,t in parts.items():
    d=v[v.sid.isin(t.index)]
    for m in ['All','Q','K']:
        for k in ['All','Pure','Mixed']:
            u=d[((m=='All')|(d['mode']==m))&((k=='All')|(d.kind==k))]
            if len(u):rows.append(totals(name,u,m,k))
    if name in ['original','shifted','pilot','strict','union_original_first']:
        q=d.sort_values(['n','sid','role'],ascending=[False,True,True]).drop_duplicates('job')
        out=q[['job','sid','role','status','existing','depends']].join(s[['representative','prefix_sha','trace_sha','n','pos','competitor','token','uid','mode','kind','platform']],on='sid')
        out['program']=out.job.map(jobs.program)
        save(out.sort_values(['status','job']),'queue_'+name)
tot=pd.DataFrame(rows);save(tot,'budget')
a0=tot[tot['mode'].eq('All')&tot.kind.eq('All')]
print(a0[['scope','states','tasks','ready_roles','ready_ABC','distinct_ready','new_min','conditional','new_max']].to_string(index=False))
u=s[s.group=='shifted'].dropna(subset=['A_src','B_src']).copy()
for t in 'ABC':u[t+'_grade']=u[t+'_src'].map(iv.grade)
save(u.reset_index(),'observed_triples')

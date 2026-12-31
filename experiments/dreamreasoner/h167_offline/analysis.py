import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

rng=np.random.default_rng(167)
def stat(x):
    v=np.asarray(x,float);n=len(v)
    if n==0:return {}
    if n<=24:
        # Exact two-sided sign test on task means, split into two independent sums.
        def sums(vals):
            a=np.zeros(1)
            for x in vals:a=np.r_[a+x,a-x]
            return np.sort(a)
        a,b=sums(v[:n//2]),sums(v[n//2:])
        threshold=abs(v.sum())-1e-12
        p=1.0 if threshold<=0 else 2*np.searchsorted(b,-threshold-a,side='right').sum()/(len(a)*len(b))
    else:
        p=(1+sum(np.count_nonzero(abs((rng.integers(2,size=(1000,n))*2-1)@v)>=abs(v.sum())-1e-12) for _ in range(50)))/50001
    ci=np.quantile(rng.choice(v,(10000,n)).mean(1),[.025,.975]) if n>=5 else [None,None]
    return dict(mean=v.mean(),lo=ci[0],hi=ci[1],p=p)
def adjust(tab):
    df=pd.DataFrame(tab)
    df['holm']=np.nan
    for name,q in df[df.p.notna()].groupby('family'):
        v=q.p.sort_values()
        df.loc[v.index,'holm']=np.minimum(1,np.maximum.accumulate(v.values*np.arange(len(v),0,-1)))
    v=df.p.dropna().sort_values()
    df.loc[v.index,'holm_all']=np.minimum(1,np.maximum.accumulate(v.values*np.arange(len(v),0,-1)))
    return df
tests=[];bytask=[];headrows=[]
def diff(t,name,group,metrics,primary=False,heads=False,by=['uid','mode']):
    groups=t.groupby(by+[group],sort=True)
    for k in metrics:
        p=groups[k].mean().unstack().reindex(columns=[1,0]).dropna()
        d=p.groupby(level='uid').mean()
        label='attention_main' if primary else name.split('/')[0]+'_secondary'
        tests.append(dict(family=label,contrast=name,measure=k,n1=int(t[group].sum()),n0=int((1-t[group]).sum()),tasks=len(d),strata=len(p),
                          first=d[1].mean(),control=d[0].mean(),**stat(d[1]-d[0])))
        bytask.extend(dict(contrast=name,measure=k,uid=u,first=r[1],control=r[0]) for u,r in d.iterrows())
    if not heads or not len(p):return
    # Compare direction relative to choosing the BF-preferred position, 1152 heads jointly.
    mat={}
    for ix,w in groups:
        mat[ix]=(res[w['index']]*w.orientation.to_numpy()[:,None,None]).mean(0)
    gaps=np.stack([mat[(*j,1)]-mat[(*j,0)] for j in p.index]).reshape(len(p),-1)
    gaps=pd.DataFrame(gaps,index=p.index).groupby(level='uid').mean().values
    n=len(gaps)
    assert n<=15
    signs=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    scores=(signs@gaps)/np.maximum(np.linalg.norm(gaps,axis=0),1e-9)
    mx=abs(scores).max(1)
    for i,val in enumerate(gaps.mean(0)):
        headrows.append(dict(contrast=name,layer1=i//32+1,head1=i%32+1,tasks=n,gap=val,p=np.mean(abs(scores[:,i])>=abs(scores[0,i])-1e-10),
                            maxT=np.mean(mx>=abs(scores[0,i])-1e-10)))
def paired(t,name,x,y):
    if not len(t):return
    w=t[['uid']].assign(first=np.asarray(x,float),control=np.asarray(y,float)).dropna()
    d=w.groupby('uid').mean()
    tests.append(dict(family=name.split('/')[0],contrast=name,measure='paired',tasks=len(d),strata=len(w),
                  first=d['first'].mean(),control=d.control.mean(),only1=sum(w['first']>w.control),only0=sum(w['first']<w.control),
                  count1=w['first'].sum(),count0=w.control.sum(),**stat(d['first']-d.control)))
    bytask.extend(dict(contrast=name,measure='paired',uid=u,first=r['first'],control=r.control) for u,r in d.iterrows())
res=np.load(io.BytesIO(y.read('heads.npz')))['residual']
g=pd.read_csv(out/'forks.csv.gz',low_memory=False).copy()
assert np.allclose(res[g['index']].mean((1,2)),g.residual,atol=2e-6)
g['absolute']=abs(g.residual)
g['history_mean']=(g.historyR+g.historyL)/2
g['history_gap']=(g.historyL-g.historyR)*g.orientation
g['weak']=1-g[['pL','pR']].max(axis=1)
g['loglength']=np.log2(g.length)
g['logpair']=(g.rl_log-g.raw/2)
for i in range(1,5):g['q'+str(i)]=g['layers_'+str(i)]*g.orientation
primary=['residual_aligned','absolute','history_mean','history_gap','copy_excess','logpair']
extra=['matched_aligned','rl_excess','q1','q2','q3','q4','weak','distance','loglength','past_freq','past_copy','masks']
for case,control in [('loss','both_ok'),('loss','gain'),('gain','both_bad')]:
    d=g[g.outcome.isin([case,control])].copy()
    d['group']=(d.outcome==case).astype(int)
    key=case+'-'+control
    diff(d,'fork/'+key,'group',primary,True,True)
    diff(d,'sensitivity/'+key,'group',extra)
    for test,p0 in [('Q',d[d['mode']=='Q']),('K',d[d['mode']=='K']),('Pure',d[d.kind=='Pure']),('Mixed',d[d.kind=='Mixed']),('strict',d[d.strict]),('proof',d[d.proof!='uid_only']),('other',d[d.bench!='aime'])]:
        if len(p0):diff(p0,'subset/'+key+'/'+test,'group',primary)
    if case=='loss' and control=='both_ok':
        diff(d,'fixed/'+key,'group',primary,by=['uid','mode','A_sha'])
save(headrows,'heads.csv.gz')
def summary(t,keys,metrics):
    return t.groupby(keys).agg(n=('uid','size'),tasks=('uid','nunique'),**{m:(m,'mean') for m in metrics}).reset_index()
save(pd.concat([summary(g,ks,primary+extra) for ks in [['outcome'],['mode','kind','outcome'],['bench','mode','kind','outcome']]],ignore_index=True),'fork_summary.csv')
# Earliest textual difference. A rejected solution can contain a locally correct token.
t=g[g.delta!=0].copy()
for end in ['past','fork','token','word','coverage']:
    for side,sign in [('bad',1),('ok',-1)]:
        t[side+'_'+end]=np.where(t.delta==sign,t['A_'+end],t['B_'+end])
assert t[['bad_past','ok_past']].notna().all().all()
save(t,'changed.csv.gz')
for name,q in [('all',t),('Q',t[t['mode']=='Q']),('K',t[t['mode']=='K']),('Pure',t[t.kind=='Pure']),('Mixed',t[t.kind=='Mixed']),('not_aime',t[t.bench!='aime'])]:
    w=q.drop_duplicates('pair')
    paired(w,'first/'+name,w.bad_past>0,w.ok_past>0)
    paired(w,'frequency/'+name,np.log1p(w.bad_past),np.log1p(w.ok_past))
    paired(q,'at_fork/'+name,q.bad_fork>0,q.ok_fork>0)
op=pd.read_csv(y.open('operands.csv'))
cases=read(155,'cases.csv').reset_index(names='id')
op=op.merge(cases[['id','uid','mode','stable_operand','result','operand','operand_end','final_text','b']],on=['id','uid','mode'],validate='1:1')
assert len(op)==272
def count(row):
    a=jobs[row.job];p=history(a)
    assert forecast(a,row.R)==int(row.prior)+15
    assert np.isclose(p.count(row.prior+15)/max(1,len(p)),row.past_freq)
    return p.count(row.prior+15),p.count(row.truth+15)
op[['prior_n','truth_n']]=[count(r) for r in op.itertuples()]
op['wrong']=(op.prior!=op.truth).astype(int)
op['incorrect_written']=(op.written!=op.truth).astype(int)
save(op,'digits.csv')
save(summary(op,['mode','first','wrong'],['past_copy','copy_excess','past_freq','pR','incorrect_written']),'digits_summary.csv')
for name,v in [('all',op),('stable',op[op.stable_operand]),('right',op[op['first']=='right']),('left',op[op['first']=='left']),('Q',op[op['mode']=='Q']),('K',op[op['mode']=='K']),('omit109',op[op.uid!='omni/109'])]:
    diff(v,'digit/'+name,'wrong',['copy_excess','past_copy','past_freq','pR','rl_excess'])
    wrong=v[v.wrong==1]
    paired(wrong,'digit_history/'+name,wrong.prior_n>0,wrong.truth_n>0)
    paired(wrong,'digit_count/'+name,np.log1p(wrong.prior_n),np.log1p(wrong.truth_n))

ar=pd.read_csv(out/'arithmetic.csv.gz')
v=ar[ar['first']&ar.bench.ne('train')]
e=v[v.err==1]
for name,h in [('all',e),('Q',e[e['mode']=='Q']),('K',e[e['mode']=='K']),('omit2057',e[e.uid!='aime/2057']),('not_aime',e[e.bench!='aime']),('one',e[e.ndiff==1]),('unique',e.drop_duplicates(['uid','eq','val']))]:
    paired(h,'number/'+name,h.got_n>0,h.true_n>0)
    q=h[h.ndiff==1]
    paired(q,'single/'+name,q.got_freq>0,q.true_freq>0)
    paired(q,'freq/'+name,np.log1p(q.got_freq),np.log1p(q.true_freq))
v=v.assign(seen=(v.got_n>0).astype(int))
diff(v,'eq/incorrect-correct','err',['seen'])
save(summary(v,['bench','mode','err'],['seen','cut']),'eq_summary.csv')
# Same ordered operands and operation, first occurrence in both branches after split.
pa=g[['id','uid','mode','kind','bench','outcome','different','bl','pair','Adig','Bdig']]
for side in 'AB':
    sel=v[['digest','eq','start','err','val','got_n','true_n','cut']]
    pa=pa.merge(sel.add_prefix(side),left_on=[side+'dig']+(['Aeq'] if side=='B' else []),
        right_on=[side+'digest']+(['Beq'] if side=='B' else []))
pa=pa[(pa.different>=0)&(pa.Astart>=pa.different)&(pa.Bstart>=pa.different)]
save(pa,'same_equation.csv.gz')

# Each digit compared with other positions of its own numeral. Stable order under ties.
for idx,r in e[e.ndiff==1].iterrows():
    assert r.got_digit!=r.true_digit
paired(e[e.ndiff==1],'number/placebo',e.loc[e.ndiff==1,'got_n']>0,e.loc[e.ndiff==1,'other_hits'])
pp=[]
for r in v.itertuples():
    times=np.fromstring(r.rhs,sep=' ',dtype=int)
    operands=np.fromstring(r.operands,sep=' ',dtype=int)
    assert len(times)==len(str(r.val))
    for j,(val,right,at) in enumerate(zip(str(r.val),str(r.truth),times)):
        other=np.delete(times,j)
        pp.append(dict(uid=r.uid,bench=r.bench,mode=r.mode,sha=r.sha,digest=r.digest,eq=r.eq,start=r.start,
             op=r.op,width=len(times),j=j,place=len(times)-j-1,val=r.val,correct=r.truth,written_digit=val,target_digit=right,
             step=at,err=int(val!=right),ndiff=r.ndiff,operand_last=operands.max(),gap=at-operands.max(),
             pending=sum(operands>at),same_step=sum(operands==at),before=int(at<operands.max()),
             simultaneous=int(at==operands.max()),all_hidden=int(at<=operands.min()),
             ahead=int(at<other.min()),after=int(at>other.max()),slower=int(at>operands.max()),
             late_frac=np.mean(operands>at),same_frac=np.mean(operands==at),
             sibling_gap=np.mean(other>at)-np.mean(other<at)))
df=pd.DataFrame(pp)
save(df,'digit_steps.csv.gz')
one=df[df.ndiff==1]
metrics=['before','simultaneous','slower','all_hidden','late_frac','ahead','sibling_gap']
for name,sub in [('all',one),('Q',one[one['mode']=='Q']),('K',one[one['mode']=='K']),('other',one[one.bench!='aime']),('omit2057',one[one.uid!='aime/2057'])]:
    if len(sub):diff(sub,'siblings/'+name,'err',metrics,by=['uid','digest','eq'])
for name,sub in [('all',df),('Q',df[df['mode']=='Q']),('K',df[df['mode']=='K']),('other',df[df.bench!='aime']),('omit2057',df[df.uid!='aime/2057'])]:
    diff(sub,'timing/'+name,'err',metrics,by=['uid','mode','op','width','j'])
save(summary(df,['mode','err'],metrics),'timing_summary.csv')
# What was chosen at the two actual candidates? Compare both final texts at one coordinate.
records=[]
for r in g.itertuples():
    job=jobs[r.job];pre=history(job)
    for k,j in [('L',r.L),('R',r.R)]:
        initial=forecast(job,j)
        x,y0=getattr(r,'A_'+k),getattr(r,'B_'+k)
        if x==y0:continue
        assert (x if j==r.A else y0)==initial
        earlygrade=int(r.delta*(1 if j==r.B else -1))
        later=y0 if j==r.A else x
        records.append(dict(uid=r.uid,id=r.id,pair=r.pair,bench=r.bench,mode=r.mode,kind=r.kind,side=k,pos=r.bl+j,
                strict=r.strict,no_follow=r.no_follow,initial=initial,later=later,n_initial=pre.count(initial),n_later=pre.count(later),
                outcome=r.outcome,grade_gap=earlygrade,copy_excess=r.copy_excess if k=='R' else None))
rc=pd.DataFrame(records)
save(rc,'changed_positions.csv')
for name,q in [('all',rc),('Q',rc[rc['mode']=='Q']),('K',rc[rc['mode']=='K']),('Pure',rc[rc.kind=='Pure']),('Mixed',rc[rc.kind=='Mixed']),('strict',rc[rc.strict])]:
    c=q[q.grade_gap!=0].drop_duplicates(['pair','pos'])
    if len(c):
        wrong=np.where(c.grade_gap==1,c.n_later,c.n_initial)
        right=np.where(c.grade_gap==1,c.n_initial,c.n_later)
        paired(c,'position/'+name,wrong>0,right>0)
    paired(q,'postpone/'+name,q.n_later>0,q.n_initial>0)
rr=rc[(rc.side=='R')&(rc.grade_gap!=0)].copy()
rr['bad']=(rr.grade_gap<0).astype(int)
diff(rr,'right/changed','bad',['copy_excess'])

# Retain simultaneous commits as their own category, include repeated positions only once per state.
g['r_bad']=g.R_written_diff.astype(int)
for name,q in [('all',g),('seen',g[g.R_prior_n>0]),('strict',g[g.strict]),('Q',g[g['mode']=='Q']),('K',g[g['mode']=='K'])]:
    diff(q,'right_change/'+name,'r_bad',['copy_excess','past_copy','pR','rl_excess'])
tk=Tokenizer.from_file(str(source(150,'tokenizer.json')))
def category(t):
    x=tk.decode([t],skip_special_tokens=False).strip()
    return 'digit' if x.isdigit() else ('word' if any(c.isalpha() for c in x) else 'symbol')
rc['types']=[category(x)+'/'+category(y) for x,y in zip(rc.initial,rc.later)]
rc['age']=rc.n_later.gt(0).astype(int)-rc.n_initial.gt(0).astype(int)
sel=rc[(rc.n_initial>0)&(rc.n_later==0)]
for cat,z0 in rc.groupby('types'):
    paired(z0,'type/'+cat,z0.n_later>0,z0.n_initial>0)
paired(sel[sel.grade_gap!=0],'grade/drop',sel.loc[sel.grade_gap!=0,'grade_gap']<0,sel.loc[sel.grade_gap!=0,'grade_gap']>0)
save(rc,'changed_positions.csv')
ph=pd.concat([allrows[['bl',k+'dig']].set_axis(['bl','digest'],axis=1) for k in 'AB']).drop_duplicates('digest')
df=df.merge(ph,how='left',on='digest',validate='m:1').merge(v[['digest','eq','result']],on=['digest','eq'],validate='m:1')
df['same_block']=((df.start-df.bl)//32==((df.result+df.width-1-df.bl)//32))
df['operand_width']=df['eq'].str.len()-1
df['position']=(df.result+df.j-df.bl)%32
df['group']=df.position//8
nonloop=set(s.Adig)|set(s.Bdig)
df['rated_text']=df.digest.isin(nonloop)
save(df,'digit_steps.csv.gz')
for name,q,cols in [('sameblock',df[df.same_block],[]),('rated',df[df.rated_text],[]),('width',df,['operand_width']),('position',df,['group']),
                    ('dedup',df.drop_duplicates(['uid','mode','eq','val','j']),[]),('one',df[df.ndiff<=1],[])]:
    diff(q,'robust/'+name,'err',['slower'],by=['uid','mode','op','width','j']+cols)
save(adjust(tests),'tests.csv')
save(bytask,'tasks.csv.gz')
save_refs('test_inputs.json')
print('same operation',len(pa),'discordant',len(pa[pa.Aerr!=pa.Berr]))
print(pd.DataFrame(tests).query("contrast in ['fork/loss-both_ok','fork/loss-gain','digit/all','number/all','first/all']").to_string(index=False))

from common import *
rng=np.random.default_rng(17902)
a=source('h174_joint_risk','states.csv.gz')
x=a[a.forced_both&~a.tie_q&~a.tie_bf&~a.top_tied&a.same_rank&~a.threshold_disagreement].copy()
assert len(x)==48310 and not x.duplicated(['mode','state','src']).any()
x['T']=x.top_changed
x['P']=x.rank_changed
x['only']=x['T']*(1-x.P)
x['all']=1
x['margin']=x.q_first-x.other
assert (x.definite.eq((x.upper<x.other)&(x.margin>0))).all()
x['domain']=x.uid.str.split('/').str[1]
x['ambiguous']=x.possible-x.definite
save(x,'eligible_gz')
assert (x.possible<=x['only']).all()
tests=[];task=[];raw=[];matched=[]
for label,q in [('all',x),('unique',x.sort_values('src').drop_duplicates(['mode','state'])),('H64',x[x.src=='H64']),
                ('H84',x[x.src=='H84']),('gate',x[x.gate==1]),('extra',x[x.gate==0]),
                ('code',x[x.domain=='code']),('math',x[x.domain=='math']),('omni',x[x.domain=='omni'])]:
    cols=['all','T','only','definite','possible']
    group=q.groupby(['uid','mode'])[cols].sum()
    for m,h in q.groupby('mode'):
        raw.append(dict(scope=label,mode=m,tasks=h.uid.nunique(),**h[cols].sum().to_dict()))
    for den in ['T','only','all']:
        # Each UID votes once. Numerator bounds are adverse to the hypothesized sign K > Q.
        g=group[group[den]>0].unstack().dropna()
        dK=g.definite.K/g[den].K;dQ=g.definite.Q/g[den].Q
        hiQ=g.possible.Q/g[den].Q;hiK=g.possible.K/g[den].K
        base=dict(scope=label,den=den)
        for j in g.index:
            task.append(dict(**base,uid=j,nK=g[den].K[j],nQ=g[den].Q[j],K=dK[j],Q=dQ[j],Khigh=hiK[j],Qhigh=hiQ[j]))
        for side,kk,qq in [('confirmed',dK,dQ),('min_diff',dK,hiQ),('max_diff',hiK,dQ)]:
            if side=='max_diff' and np.array_equal(dK,hiK): continue
            if side=='min_diff' and np.array_equal(dQ,hiQ):continue
            row=dict(**base,endpoint=side,Q=qq.mean(),K=kk.mean(),nK=g[den].K.sum(),nQ=g[den].Q.sum(),
                     **paired((kk-qq).values,rng))
            tests.append(row)
        if den=='T' and len(g):
            # Paired UID-resampled ratio-of-sums, preserves the step-weighted estimand.
            u=g[['T','definite','possible']]
            w=rng.multinomial(len(u),np.ones(len(u))/len(u),size=20000)
            for name,col in [('confirmed','definite'),('min_diff','possible')]:
                k=w@u.definite.K.values/(w@u['T'].K.values)
                t=w@u[col].Q.values/(w@u['T'].Q.values)
                lo,hi=np.quantile(k-t,[.025,.975])
                matched.append(dict(scope=label,endpoint=name,tasks=len(g),Q=u[col].Q.sum()/u['T'].Q.sum(),
                     K=u.definite.K.sum()/u['T'].K.sum(),lo=lo,hi=hi))
t=holm(pd.DataFrame(tests))
save(t,'comp_tests');save(raw,'comp_counts');save(task,'comp_task');save(matched,'comp_pooled')
same=x.merge(x,on=['src','uid','state'],suffixes=('_Q','_K'))
same=same[(same.mode_Q=='Q')&(same.mode_K=='K')]
save(same,'identical_state')
print('same state',len(same),'both T',sum(same.T_Q*same.T_K))
print(t[t.scope.isin(['all','unique','H64','H84'])][['scope','den','endpoint','tasks','Q','K','diff','lo','hi','positive','negative','p','holm']].round(5).to_string(index=False))
record('comp_inputs',files)

"""H134: read only the archived choice records. No learned parameters."""
from pathlib import Path
import orjson as js,hashlib,gzip,json,sys,platform,re
import pandas as pd,numpy as np
from collections import Counter
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,low_memory=False)
def save(x,f):pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.13g')
def periodic(v):
    for k in range(1,min(256,len(v)//3)+1):
        m=max(64,3*k)
        if len(v)>=m and v[-m:-k]==v[-m+k:]:return k
    return 0
def gram(v,n=32):return {tuple(v[i:i+n]) for i in range(len(v)-n+1)}
def boxed(t):
    s=t.split('</think>')[-1];i=s.rfind('\\boxed{')
    if i<0:return ''
    j=i+7;level=1
    while j<len(s) and level:
        level+=(s[j]=='{')-(s[j]=='}');j+=1
    return s[i+7:j-1] if not level else ''
def inspect(s):
    t=s['text'];seq=s['tokens']
    return dict(length=len(seq),cap=int(len(seq)==24576),period=periodic(seq),closed=int('</think>' in t),box=boxed(t))
def advance(stream,n,block):
    for i in range(n-1,len(stream['steps'])):
        if stream['steps'][i][0]==block:yield i+1,stream['steps'][i]
def run():
    data=read('forks.csv')
    s={a['key']:a for a in map(js.loads,gzip.open(D/'branches.jsonl.gz'))}
    profiles={k:inspect(v) for k,v in s.items()}
    manifest=read('manifest.csv').set_index('key')
    ann=pd.read_csv(D/'annotations.tsv',sep='\t')
    assert ann.case.tolist()==list(range(1,85))
    rows=[]
    for r in data.itertuples():
        a,b=s[r.left],s[r.right];x,y=a['tokens'],b['tokens']
        assert manifest.at[r.left,'grade']==r.goldA and manifest.at[r.right,'grade']==r.goldB
        p=next(j for j,(u,v) in enumerate(zip(x,y)) if u!=v)
        assert p==r.first and p>=r.bl
        lkey,wkey=(r.left,r.right) if r.delta==1 else (r.right,r.left)
        fail,win=profiles[lkey],profiles[wkey]
        assert fail['cap']==int(ann.loc[r.case-1,'endpoint']=='limit') and not win['cap']
        # First different action inside the block of first unequal written tokens.
        m=r.first_block
        A=list(advance(a,r.ln if m==r.bl else 1,m))
        B=list(advance(b,r.rn if m==r.bl else 1,m))
        (ia,sa),(ib,sb)=next((u,v) for u,v in zip(A,B) if u[1][3:5]!=v[1][3:5])
        assert sa[1]==sb[1]==r.decision_step and sa[2]==sb[2] and sa[3]!=sb[3]
        assert (ia in a['edits'])!=(ib in b['edits'])
        swapped='A' if ia in a['edits'] else 'B'
        # Any additional edits in the actual first divergent block and afterwards.
        late=[stream['steps'][j-1][0] for stream,start in [(a,ia),(b,ib)] for j in stream['edits'] if j>start]
        u,v=x[m+32:m+160],y[m+32:m+160]
        isol=(m not in late)
        extra=dict(fail_key=lkey,win_key=wkey,lag=p-r.bl,first_pos=p-m,swap_at_divergence=swapped,
              swap_won=int((swapped=='B')==(r.delta==1)),different_orientation=int(swapped=='A'),actual_ln=ia,actual_rn=ib,
              more_same_block=int(not isol),later_after_first=len(late),subsequent_after_block=sum(j>m for j in late),
              free_after_first=min([j-m-32 for j in late],default=99999),
              first_diff_persist=int(not gram(u)&gram(v)) if min(len(u),len(v))>=128 else np.nan,
              first_block_changes=sum(i!=j for i,j in zip(x[m:m+32],y[m:m+32])),
              **{'fail_'+k:v for k,v in fail.items()},**{'win_'+k:v for k,v in win.items()})
        rows.append(extra)
    t=pd.concat([data,pd.DataFrame(rows)],axis=1).merge(ann,on='case',validate='m:1')
    t['loop']=t.fail_period.gt(0).astype(int);t['review']=t.endpoint.eq('review').astype(int)
    t['endclass']=np.select([t.loop.eq(1),t.fail_cap.eq(1)],['loop','unfinished'],t.endpoint)
    t['both_signs']=t.groupby('case').delta.transform('nunique')>1
    t['current_clean']=(t.placement=='current_alone').astype(int)
    t['newplan']=(t.start=='P').astype(int)
    t['bf_second']=t.bf_b
    t['followups']=t.next_changes_A+t.next_changes_B
    t['growth']=t.fail_length-t.win_length
    assert (t.groupby('case').uid.nunique()==1).all() and (t.groupby('case')['mode'].nunique()==1).all()
    save(t,'all_133.csv')
    unique=[]
    for i,z in t.groupby('case'):
        r=z.iloc[0]
        u={c:r[c] for c in ['case','uid','mode','first','first_block','start','endpoint','endclass','note','win_key','fail_key',
            'win_length','fail_length','win_box','fail_box','fail_cap','fail_period','fail_closed','both_signs','growth','first_diff_persist']}
        u.update(rows=' '.join(map(str,z.row)),n=len(z),kind='+'.join(sorted(z.kind.unique())),fix=int(z.fixed.sum()),loss=int(z.spoiled.sum()),
              has_original=int(z.local.max()),has_clean=int(z.current_clean.max()),swap_won_unique=int(z.swap_won.iloc[0]) if z.swap_won.nunique()==1 else np.nan)
        unique.append(u)
    cases=pd.DataFrame(unique)
    save(cases,'cases84.csv')
    summary=[];contrasts=[];outcomes=[];reps=20000;seed=134001
    uids=sorted(t.uid.unique());gen=np.random.default_rng(seed)
    W=gen.multinomial(len(uids),np.full(len(uids),1/len(uids)),size=reps).astype('f')
    signs=(2*gen.integers(2,size=(reps,len(uids)),dtype='i2')-1).astype('f')
    def describe(q,k,x,label):
        return dict(mode=q,kind=k,subset=label,n=len(x),tasks=x.uid.nunique(),cases=x.case.nunique(),fixed=x.fixed.sum(),spoiled=x.spoiled.sum(),
             clean=x.current_clean.sum(),same_block_extra=(x.placement=='current_with_more').sum(),late=x.same_after_fork.sum(),
             loop=x.loop.sum(),unfinished=x.fail_cap.sum()-x.loop.sum(),review=x.review.sum(),same_idea=(x.start=='S').sum(),
             later=x.later.sum(),median_edits=x.followups.median(),both=x.both.sum(),median_lag_blocks=x.blocks_to_first.median())
    for q in ['both','Q','K']:
        for k in ['All','Pure','Mixed']:
            g=t[((q=='both')|(t['mode']==q))&((k=='All')|(t.kind==k))]
            for label,h in [('all',g),('fixed',g[g.delta==1]),('spoiled',g[g.delta==-1]),('clean',g[g.current_clean==1]),('bf_clean',g[(g.current_clean==1)&(g.bf_b==1)]),
                    ('no_review',g[g.review==0]),('clean_no_review',g[(g.review==0)&(g.current_clean==1)]),('single_sign',g[~g.both_signs]),
                    ('BF_topB',g[g.bf_b==1]),('late',g[g.local==0]),('no_next128',g[g.no_followup]),('first_only',g.sort_values(['bl','step']).drop_duplicates(['uid','mode']))]:
                summary.append(describe(q,k,h,label))
            for col in ['placement','response','endclass','start']:
                for key,z in g.groupby(col):outcomes.append(describe(q,k,z,col+'='+str(key)))
            for f in ['current_clean','same_after_fork','both','adjacent','bf_second','newplan','fail_cap','loop','review','first_diff_persist','growth','blocks_to_first']:
                z=g.dropna(subset=[f]);a=z[z.delta==1];b=z[z.delta==-1]
                v=dict(mode=q,kind=k,feature=f,nfix=len(a),nloss=len(b),tfix=a.uid.nunique(),tloss=b.uid.nunique(),fix=a[f].mean(),loss=b[f].mean(),
                       diff=a[f].mean()-b[f].mean(),lo=np.nan,hi=np.nan,p=np.nan)
                if min(v['tfix'],v['tloss'])>=10:
                    def tab(x):return x.groupby('uid')[f].agg(['sum','size']).reindex(uids,fill_value=0).to_numpy(float)
                    ma,mb=tab(a),tab(b);s=W@np.column_stack([ma,mb]);s=s[(s[:,1]>0)&(s[:,3]>0)]
                    dx=s[:,0]/s[:,1]-s[:,2]/s[:,3]
                    if np.std(dx)>1.e-10:
                        v['lo'],v['hi']=np.quantile(dx,[.025,.975])
                        v['p']=(1+(abs(dx-v['diff'])>=abs(v['diff'])-1.e-10).sum())/(len(dx)+1)
                contrasts.append(v)
    tests=pd.DataFrame(contrasts)
    for (q,k),h in tests.groupby(['mode','kind']):
        p=h.p.fillna(1).sort_values()
        tests.loc[p.index,'holm12']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    tests.loc[tests.p.isna(),'holm12']=np.nan
    save(summary,'summary.csv');save(outcomes,'details.csv');save(tests,'tests.csv')
    # Only conditional splits among outcome-changing pairs. Do not treat as treatment effect.
    balance=[]
    for tag,h in [('all',t),('no_review',t[t.review==0]),('clean',t[t.current_clean==1]),('BF_topB',t[t.bf_b==1]),('clean_BF',t[(t.bf_b==1)&(t.current_clean==1)])]:
        m=h.groupby('uid').delta.sum().reindex(uids,fill_value=0).to_numpy('f')
        balance.append(dict(subset=tag,n=len(h),tasks=h.uid.nunique(),net=int(m.sum()),p_flip=(1+(abs(signs@m)>=abs(m.sum())).sum())/(reps+1)))
    save(balance,'signs.csv')
    np.savez_compressed(D/'sampling.npz',uid=np.array(uids),counts=W.astype('i2'),signs=signs.astype('i1'),seed=seed)
    print(cases.endclass.value_counts());print(pd.crosstab(t.endclass,t.delta));print(pd.DataFrame(balance))
    print(tests.query("holm12<0.05")[['mode','kind','feature','diff','holm12']])
    print(t.groupby('placement').followups.agg(['min','median','max']))
    print(cases[['has_original','has_clean','both_signs']].sum())
    (D/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,orjson=js.__version__,seed=seed,reps=reps),indent=2))
if __name__=='__main__':run()

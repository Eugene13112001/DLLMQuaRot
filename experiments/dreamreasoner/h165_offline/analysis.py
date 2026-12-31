"""H165. Paired comparisons, text-level checks and direct arithmetic evidence."""
from collect import D,source,save,table,lines,refs,Counter,pd,np,js,re,hashlib
import math,gzip
s=pd.read_csv(D/'branches.csv.gz',low_memory=False)
u=s[s.primary]
m=pd.read_csv(D/'markers.csv.gz')
v=pd.read_csv(D/'texts.csv')
p=pd.read_csv(D/'proposals.csv')
T=dict(lines(161,'texts'))
o=s[s.family=='order']
w=u.dropna(subset='A_w512_check')
assert (len(o),len(u),len(w))==(3670,1068,954)
assert not (s.A_pre_check.dropna()!=s.B_pre_check.dropna()).any()
def exact(uid,d):
    # Sign reversal for all rows of a task jointly, including both quantizers.
    h=Counter()
    for i,x in zip(uid,d):h[i]+=int(x)
    dist=Counter({0:1})
    for x in h.values():
        if not x:continue
        z=Counter()
        for a,b in dist.items():z[a+x]+=b;z[a-x]+=b
        dist=z
    return sum(b for a,b in dist.items() if abs(a)>=abs(sum(h.values())))/sum(dist.values())
assert exact(['a','a','b'],[1,1,1])==.5
def groups(t):
    yield 'all',t
    for by in ['mode','kind',['mode','kind']]:
        for g,h in t.groupby(by):
            yield '_'.join(g) if isinstance(g,tuple) else g,h
def metrics(t,a,b):
    d=b-a
    return dict(n=len(t),tasks=t.uid.nunique(),A=int(a.sum()),B=int(b.sum()),
                both=int(((a==1)&(b==1)).sum()),A_only=int((d<0).sum()),B_only=int((d>0).sum()),
                delta_pp=100*d.mean(),p=exact(t.uid,d))
def holm(t,field='p'):
    x=t[field].sort_values()
    return (x*np.arange(len(x),0,-1)).cummax().clip(upper=1).reindex(t.index)
def compare():
    sets={'primary':u,'all_order':o,'picked_conflict':o[o.pick&o.conflict],
          'rated':o[o.include=='rated'],'strict':u[u.strict],'isolated':u[u.no_follow],
          'controls':s[s.family=='forced'],'unique_directed':w.drop_duplicates(['mode','kind','Adig','Bdig']),
          'inside':w[(w.different>=0)&(w.different<w.start)],'later':w[w.different>=w.start]}
    rows=[]
    for label,t in sets.items():
        for period in (['pre','w128','w512','w2048','equal','diff','full'] if label in ['primary','all_order','controls','picked_conflict'] else ['w512']):
            for g,h in groups(t.dropna(subset=['A_'+period+'_check','B_'+period+'_check'])):
                if not len(h):continue
                for tag in ['check','doubt','retract','linked']:
                    a,b=[h[k+'_'+period+'_'+tag] for k in 'AB']
                    r=dict(scope=label,period=period,group=g,tag=tag,**metrics(h,a,b))
                    if tag!='linked':
                        for k in 'AB':r[k+'_mentions']=int(h[k+'_'+period+'_'+tag+'_n'].sum())
                    f=(b-a)*h.delta
                    test=(h.include=='rated')&(a!=b)
                    r.update(discord_rated=int(test.sum()),marker_win=int((f[test]>0).sum()),marker_loss=int((f[test]<0).sum()),
                             p_win=exact(h.uid[test],f[test]) if test.any() else None)
                    rows.append(r)
    res=pd.DataFrame(rows)
    h=res[(res.scope=='primary')&(res.period=='w512')]
    assert len(h)==36
    res.loc[h.index,'holm36']=holm(h)
    res.loc[h.index,'win_holm36']=holm(h.fillna({'p_win':1}),'p_win')
    timing=res[(res.scope=='primary')&(res.group=='all')&(res.tag=='check')&(res.period!='pre')]
    res.loc[timing.index,'holm6']=holm(timing)
    save(res,'statistics.csv')
    print(res.loc[h.index].query("tag=='check' or group=='all'").round(4).to_string(index=False))
    print(res.query("group=='all' and tag=='check' and (period=='w512' or scope=='primary')").round(4).to_string(index=False))
    save(s.groupby(['family','include','mode','kind'],dropna=False).agg(n=('key','size'),tasks=('uid','nunique'),primary=('primary','sum'),window=('A_w512_check','count')).reset_index(),'inventory.csv')
def manual():
    # Source marker numbers, zero-based; one contextual review, exploratory.
    with gzip.open(D/'markers.csv.gz') as f:assert hashlib.sha256(f.read()).hexdigest()=='bd11af8b13b38674fc736d34c949ac023ac323a1af99bcc2f7438b2e9bc965a3'
    yes=set(map(int,'''207 397 518 681 847 1119 1160 1184 1225 1250 1265 1455 1456 1606 2566 2594 3017 3337 3488 3580 3645 3756 4010 4046 4126 4135 4163 4838 4876 4940 5722 5838 5839 5844 5889 6288 6506 6511 6641 6656 6686 6689 6906 6907 7162 7185 7189 7641 7642 7678 7685 7800 7870 7874 8090 8210 8277 8553'''.split()))
    hits=[]
    mm=m[m.tag=='check']
    for r in w[w.A_w512_check!=w.B_w512_check].itertuples():
        k='A' if r.A_w512_check else 'B'
        g=getattr(r,k+'dig')
        for i in mm.index[(mm.digest==g)&mm.token.between(r.start,r.start+511)]:
            hits.append(dict(key=r.key,mode=r.mode,kind=r.kind,side=k,marker=i,recheck=int(i in yes),
                edge=int(m.at[i,'token']>=r.start+500),relative=m.at[i,'token']-r.start,
                marker_advantage=r.delta*(1 if k=='B' else -1),**m.loc[i].to_dict()))
    h=pd.DataFrame(hits)
    assert h.key.nunique()==112 and h.marker.nunique()==81 and yes<=set(h.marker)
    save(h,'manual.csv')
    j=h.sort_values('recheck',ascending=False).drop_duplicates('key')
    print('context',j.groupby(['mode','kind','recheck','marker_advantage']).size(),j.recheck.sum(),j[j.recheck==1].marker_advantage.value_counts())
    save(j.groupby(['mode','kind','side','recheck','marker_advantage']).size().reset_index(name='pairs'),'manual_summary.csv')
def delay():
    # Compare first mention after the block on matched observation windows.
    by={g:b.token.to_numpy() for g,b in m[m.tag=='check'].groupby('digest')}
    t=s[['key','uid','mode','kind','family','include','primary','start','different','available','delta','outcome','no_follow']].copy()
    for k in 'AB':
        seq=[a[(a>=r.start)&(a<getattr(r,k+'_start'))]-r.start for r in s.itertuples()
             for a in [by.get(getattr(r,k+'dig'),np.array([]))]]
        first=t[k+'_first']=[a[0] if len(a) else np.nan for a in seq]
        t[k+'_n']=list(map(len,seq))
        have=t.available>=512
        assert ((t[k+'_first'][have]<512)==s.loc[have,k+'_w512_check']).all()
    t['single512']=(t.available>=512)&((t.A_first<512)^(t.B_first<512))
    t['both_equal']=(t.A_first<t.available)&(t.B_first<t.available)
    t['both_full']=t.A_first.notna()&t.B_first.notna()
    save(t,'timing_check.csv.gz')
    vals=[]
    for name,y in [('primary',t[t.primary]),('order',t[t.family=='order']),('controls',t[t.family=='forced'])]:
        for g,j in groups(y[y.available>=512]):
            z=j[j.single512]
            a=j.A_first.fillna(512).clip(upper=512)
            b=j.B_first.fillna(512).clip(upper=512)
            vals.append(dict(scope=name,group=g,n=len(j),tasks=j.uid.nunique(),single512=len(z),
                  later_both_equal=int(z.both_equal.sum()),later_both_full=int(z.both_full.sum()),
                  firstA_capped=a.mean(),firstB_capped=b.mean(),B_earlier=int((b<a).sum()),A_earlier=int((a<b).sum()),
                  p_earlier=exact(j.uid,np.sign(a-b))))
    save(vals,'delay.csv')
    rng=np.random.default_rng(165)
    summaries=[]
    for g,j in groups(w):
        diff=j.B_w512_check-j.A_w512_check
        x=diff.groupby(j.uid).agg(['sum','size']).to_numpy()
        sim=rng.integers(len(x),size=(10000,len(x)))
        b=x[sim].sum(axis=1)
        lo,hi=np.percentile(100*b[:,0]/b[:,1],[2.5,97.5])
        summaries.append(dict(group=g,n=len(j),tasks=len(x),delta_pp=100*diff.mean(),lo=lo,hi=hi))
    save(summaries,'cluster_ci.csv')
def numbers():
    z=pd.concat([s[['key','uid','family','mode','kind','include','primary','start','different','outcome']].assign(
        side=k,digest=s[k+'dig'],grade=s['grade'+k],proposal=s[k+'_proposal'],pos=s[k+'_proposal_pos'],
        hit=s[k+'_proposal_hit'],changed=s[k+'_changed_proposal'],checked=s[k+'_after_proposal_check']) for k in 'AB'],ignore_index=True)
    box={}
    for g in v.loc[v.gold.notna(),'digest']:
        nums=re.findall(r'\\boxed\s*\{\s*(\d{1,5})\s*\}',T[g].partition('</think>')[-1])
        if nums:box[g]=int(nums[-1])
    z=z.merge(v[['digest','first','gold','closed','distinct']],on='digest',validate='m:1')
    z['final_box']=z.digest.map(box)
    z['numeric']=(z.gold==z.final_box).astype(float).where(z.final_box.notna())
    z['transition']=(z.grade-z.hit).where(z.include=='rated')
    z['verified_transition']=z.numeric-z.hit
    assert z.groupby('digest').grade.nunique().max()==1
    assert not ((z.numeric!=z.grade)&z.grade.notna()&z.numeric.notna()).any()
    save(z,'sides.csv.gz')
    t=z[(z.include=='rated')&z.proposal.notna()]
    assert t.groupby('digest')[['proposal','grade']].nunique().max().max()==1
    rows=[];pairs=[]
    for name,y in [('primary',t[t.primary]),('rated_order',t[t.family=='order']),('all_rated',t),('controls',t[t.family=='forced'])]:
        for g,j in groups(y):
            f=j.sort_values('pos').drop_duplicates('digest')
            for (hit,grade,checked),b in f.groupby(['hit','grade','checked']):
                rows.append(dict(scope=name,group=g,hit=hit,grade=grade,checked=checked,texts=len(b),tasks=b.uid.nunique(),boxed=b.numeric.count()))
            q=j.pivot(index=['uid','key'],columns='side',values=['hit','grade','transition','proposal','checked','pos','different']).dropna().reset_index()
            if len(q)==0:continue
            for tag,x in [('correct_first',q.hit),('repair',q.transition==1),('lost',q.transition==-1),('check_after',q.checked),('grade',q.grade)]:
                pairs.append(dict(scope=name,group=g,tag=tag,**metrics(q,x.A.astype(int),x.B.astype(int)),
                 common_wrong=int(((q.proposal.A==q.proposal.B)&(q.hit.A==0)).sum()),
                 early_wrong=int(((q.proposal.A==q.proposal.B)&(q.hit.A==0)&(q.pos.A<q.different.A)&(q.pos.B<q.different.B)).sum())))
    save(rows,'answers.csv');save(pairs,'answer_pairs.csv')
    for f in [t[t.primary],t]:
        x=f.drop_duplicates('digest')
        print('AIME',len(x),x.numeric.count(),x.groupby(['hit','grade','checked']).size())
        print(f.loc[f.transition!=0].groupby(['uid',f.digest.str[:8],'mode','kind','side','outcome']).size())
    print(pd.DataFrame(pairs).query("group=='all' and scope=='primary'"))
    save(t[(t.transition!=0)|(t.distinct>1)|t.numeric.isna()],'answer_review.csv')
    trans=[]
    all_pairs=[]
    for label,b in [('primary',u),('rated_order',o[o.include=='rated']),('controls',s[(s.family=='forced')&(s.include=='rated')])]:
        h=b.dropna(subset=['A_proposal','B_proposal']).copy()
        h['initial']=h.B_proposal_hit-h.A_proposal_hit
        h['common_wrong']=(h.A_proposal==h.B_proposal)&(h.A_proposal_hit==0)
        h['pair']=['|'.join(sorted(x)) for x in zip(h.Adig,h.Bdig)]
        h['scope']=label
        h['both_numeric']=h.Adig.isin(box)&h.Bdig.isin(box)
        all_pairs.append(h[['scope','key','pair','uid','mode','kind','A_proposal','B_proposal','initial','delta','outcome','common_wrong','both_numeric']])
        for g,j in groups(h):
            for eligible,a in [('any',j),('box',j[j.both_numeric])]:
                for stats,r in [('events',a),('unique',a.drop_duplicates('pair'))]:
                    diff=r.initial!=0
                    fin=r.delta!=0
                    trans.append(dict(scope=label,group=g,eligible=eligible,unit=stats,n=len(r),tasks=r.uid.nunique(),
                        first_diff=int(diff.sum()),last_diff=int(fin.sum()),same_direction=int((fin&(r.initial==r.delta)).sum()),
                        reversal=int((r.initial*r.delta<0).sum()),became_both_ok=int((diff&(r.outcome=='both_ok')).sum()),
                        became_both_bad=int((diff&(r.outcome=='both_bad')).sum()),late_split=int((~diff&fin).sum()),
                        same_wrong=int(r.common_wrong.sum()),rescued=int((r.common_wrong&(r.outcome!='both_bad')).sum())))
    save(pd.concat(all_pairs),'flow.csv.gz')
    save(trans,'flow_summary.csv')
    return z
def detail(z):
    h=table(164,'events.csv').merge(table(164,'pairs.csv')[['pair','route','fate','assessment','how']],on='pair',validate='m:1')
    f=u[u.delta!=0].merge(h,on=['id','uid','mode','kind','delta','strict','no_follow'],validate='1:1').copy()
    assert len(f)==157 and f.pair.nunique()==77
    for k in ['accepted','rejected']:
        assert (f[k]==np.where((f.delta==1)==(k=='accepted'),f.B_sha,f.A_sha)).all()
        for period in ['w512','equal','full']:
            f[k+'_'+period]=np.where(f[k]==f.A_sha,f['A_'+period+'_check'],f['B_'+period+'_check'])
    save(f[['key','uid','mode','kind','delta','pair','route','fate','start','different','accepted','rejected','assessment','how']+
           [k+'_'+p for k in ['accepted','rejected'] for p in ['w512','equal','full']]],'mechanism.csv')
    print(f.groupby(['mode','kind','route']).pair.nunique())
    save(table(164,'markers.csv'),'anchors.csv')
    save(table(164,'timing.csv'),'timing.csv')
    j=pd.read_csv(D/'manual.csv',dtype={'key':str}).sort_values('recheck',ascending=False).drop_duplicates('key')
    j=j.merge(f[['key','pair','route','fate','assessment','how']],how='left',on='key',validate='1:1')
    assert j.pair.count()==26
    save(j,'discordant.csv')
    for r in [j,j[j.recheck==1]]:
        print('manual',len(r),r.pair.nunique(),r.dropna(subset='pair').uid.nunique(),exact(r.uid,r.marker_advantage))
    eq=table(161,'equations.csv.gz')
    wrong=eq.merge(table(161,'equation_decisions.csv').query('explicit'),on=['expr','stated','true'])
    rows=[]
    for r in wrong.itertuples(index=False):
        assert sum(math.prod(map(int,k.split('*'))) for k in r.expr.replace('-','+-').split('+'))==r.true!=r.stated
        b=eq[(eq.digest==r.digest)&(eq.expr==r.expr)&(eq.start>r.start)]
        ok=b[b.wrong==0]
        cues=m[(m.digest==r.digest)&(m.tag=='check')&(m.char>r.at)]
        rows.append(dict(**r._asdict(),later=len(b),corrected=len(ok)>0,last_correct=1-b.wrong.iloc[-1] if len(b) else None,
                        later_check=int(len(cues)>0),check_before_fix=int(len(ok)>0 and (cues.char<ok.start.iloc[0]).any()),
                        first_correct=ok.start.iloc[0] if len(ok) else None,evidence=ok.context.iloc[0] if len(ok) else ''))
    j=pd.DataFrame(rows)
    assert len(j)==67 and j.digest.nunique()==42
    save(j,'equations.csv')
    b=j[j.phase=='draft'].groupby('digest')[['corrected','later_check','check_before_fix','later']].max().reset_index()
    b['later']=b.later>0
    assert len(b)==33 and b.corrected.sum()==6 and b.later_check.sum()==30
    save(b,'draft_errors.csv')
    save([dict(group=g,n=len(r),**r[['corrected','later_check','check_before_fix','later']].sum().to_dict())
          for g,y in groups(z.merge(b,on='digest')) for r in [y.drop_duplicates('digest')]],'draft_summary.csv')
    a=z.merge(j.groupby('digest').agg(errors=('expr','size'),corrected=('corrected','max')).reset_index(),on='digest')
    save(a,'equation_links.csv')
    print(a.drop_duplicates('digest').groupby(['corrected','grade'],dropna=False).size())
    print(j.groupby(['phase','corrected','last_correct'],dropna=False).size())
if __name__=='__main__':
    compare();manual();delay();detail(numbers())
    (D/'sources.json').write_bytes(js.dumps({**js.loads((D/'collect.json').read_bytes()),**refs},option=js.OPT_INDENT_2))

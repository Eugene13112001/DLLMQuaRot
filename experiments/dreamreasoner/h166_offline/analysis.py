"""H166. Run from repository root with H160/161/164/165 snapshots. No solution execution."""
from pathlib import Path
import orjson as js, pandas as pd,numpy as np,hashlib,gzip,re,math,sys
from collections import Counter
from tokenizers import Tokenizer
from functools import lru_cache
if not __debug__:raise RuntimeError('Assertions required')
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
base=Path.cwd()/'out'
out=base/'h166_offline'
out.mkdir(exist_ok=True)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
refs={}
def source(i,name):
    f=base/f'h{i}_offline'/name
    h=sha(f)
    if i!=150:
        assert h=={x[66:]:x[:64] for x in (f.parent/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[name]
    else:assert h=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
    refs[str(f.relative_to(base).as_posix())]=h
    return f
def read(i,n):return pd.read_csv(source(i,n),low_memory=False)
def lines(i,n):
    with gzip.open(source(i,n+'.jsonl.gz')) as f:
        for x in f:yield js.loads(x)
def save(t,name):
    pd.DataFrame(t).to_csv(out/name,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.10g',
        compression=dict(method='gzip',mtime=0,compresslevel=3) if name.endswith('.gz') else None)
s=read(165,'branches.csv.gz')
assert len(s)==s.key.nunique()==3744 and s.primary.sum()==1068
cols=['key','uid','mode','kind','family','include','pick','conflict','primary','strict','no_follow','armA','armB','bl','step','start','different','available','Adig','Bdig','A_sha','B_sha','gradeA','gradeB','delta','outcome','A_start','B_start']
s=s[cols].copy()
s['bench']=s.uid.str.split('/').str[0]
s['pair']=['/'.join(sorted(x)) for x in zip(s.Adig,s.Bdig)]
texts=dict(lines(161,'texts'))
meta=read(165,'texts.csv').set_index('digest')
assert len(meta)==1410 and set(meta.index)==set(s.Adig)|set(s.Bdig)
ix=read(161,'index.csv').set_index('num')
m=read(165,'markers.csv.gz')
anc=read(161,'anchors.csv').merge(ix[['digest']],left_on='num',right_index=True)
assert len(anc)==104
# Independent lexical endpoint, applied identically to all domains; no outcome used.
topic=r'\b(?:assumption|assumed|reasoning|formula|approach|logic|reduction|claim|argument|interpretation|conclusion|hypothesis|statement|rule|mapping|definition|model|strategy|method|idea|algorithm|recurrence|condition|assertion|premise|generalization|equivalence|simplification|observation|inequality|constraint|theorem|lemma)\b'
cues=m[m.tag=='retract'].copy()
cues['rule']=cues.phrase.str.contains(topic,case=False)
cues['hedged']=cues.phrase.str.contains(r'\b(?:maybe|may|might|possibly|could)\b',case=False)
cues['bench']=cues.uid.str.split('/').str[0]
cues['id']=cues.index
save(cues,'cues.csv.gz')
seed=anc.query("phase=='draft' and status=='specific'")
assert len(seed)==65
# Anchor 118 requires the whole expression. An initial coefficient alone is ambiguous.
anchors={}
for r in seed.itertuples():
    g=r.digest
    stop=r.stop
    if r.num==118:stop=texts[g].index(' ). Wait',r.char)+2
    prefix=texts[g][:stop]
    anchors.setdefault(prefix,[]).append(r.num)
def spans():
    tk=Tokenizer.from_file(str(source(150,'tokenizer.json')))
    keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
    rem=[i for i in range(256) if i not in keep]
    dec=dict(zip(map(chr,keep+list(range(256,256+len(rem)))),keep+rem))
    @lru_cache(None)
    def raw(i):return bytes(dec[c] for c in tk.id_to_token(i))
    h2g={getattr(r,k+'_sha'):getattr(r,k+'dig') for r in s.itertuples() for k in 'AB'}
    need={g for g in meta.index if any(texts[g].startswith(p) for p in anchors)}
    for l in (src/'reading.txt').read_text(encoding='utf8').splitlines():
        if l:need.update(g for g in meta.index if g.startswith(l.split('|')[0]))
    result={}
    for h,x in lines(160,'sequences'):
        g=h2g.get(h)
        if g not in need or g in result:continue
        assert hashlib.sha256(js.dumps(x)).hexdigest()==g
        bs=[raw(i) for i in x]
        assert b''.join(bs).decode(errors='replace')==texts[g]
        result[g]=np.cumsum(list(map(len,bs)))
    assert set(result)==need
    return result
ends=spans()
def token(g,i):
    return int(ends[g].searchsorted(len(texts[g][:i].encode()),side='right'))
def sign(t,d):
    sums=Counter()
    for uid,x in zip(t.uid,d):sums[uid]+=int(x)
    dist=Counter({0:1})
    for x in sums.values():
        if x:
            z=Counter()
            for a,b in dist.items():z[a+x]+=b;z[a-x]+=b
            dist=z
    return sum(b for a,b in dist.items() if abs(a)>=abs(sum(sums.values())))/sum(dist.values())
def views(t):
    for b,g in [('all',t),*t.groupby('bench')]:
        yield b,'all','all',g
        for (q,k),r in g.groupby(['mode','kind']):yield b,q,k,r
        for k,r in g.groupby('kind'):yield b,'all',k,r
def screen():
    events=[];hits=[]
    by={g:list(h.itertuples()) for g,h in cues.groupby('digest')}
    for r in s.itertuples():
        row={}
        for k in 'AB':
            g=getattr(r,k+'dig')
            stop=min(meta.at[g,'draft'],getattr(r,k+'_start'))
            end=r.start+r.available
            marks=[b for b in by.get(g,[]) if r.start<=b.token<stop]
            for b in marks:
                hits.append(dict(key=r.key,side=k,digest=g,cue=b.id,rule=b.rule,hedged=b.hedged,offset=b.token-r.start,
                    equal=b.token<end,after_diff=r.different>=0 and b.token>=r.different))
            for label,lim in [('equal',end),('w512',r.start+512),('w2048',r.start+2048),('full',stop)]:
                can=lim>r.start and (lim<=end or label=='full')
                a=[b for b in marks if b.token<lim]
                for tag,n in [('any',len(a)),('rule',sum(b.rule for b in a)),('firm',sum(b.rule and not b.hedged for b in a))]:
                    row[k+'_'+label+'_'+tag]=int(n>0) if can else None
        events.append(row)
    save(hits,'cue_links.csv.gz')
    t=pd.concat([s,pd.DataFrame(events)],axis=1)
    save(t,'all.csv.gz')
    chosen=t[t.primary&t.A_equal_rule.notna()&(t.A_equal_rule!=t.B_equal_rule)]
    review=pd.DataFrame([l.split('|') for l in (src/'review.txt').read_text(encoding='utf8').splitlines() if l],columns=['cue','topic','review'])
    review.cue=review.cue.astype(int)
    z=pd.DataFrame(hits)
    paired=chosen.merge(z[z.equal&z.rule],on='key').merge(cues[['id','phrase','passage','token','char']],left_on='cue',right_on='id')
    assert set(review.cue)==set(paired.cue) and len(chosen)==paired.key.nunique()==48
    save(paired.merge(review,on='cue',validate='m:1'),'review.csv')
    rows=[]
    for scope,y in [('order',t[t.family=='order']),('picked_conflict',t[(t.family=='order')&t.pick&t.conflict]),
                    ('primary',t[t.primary]),('unique',t[t.primary].drop_duplicates(['mode','kind','Adig','Bdig'])),
                    ('strict',t[t.primary&t.strict]),('isolated',t[t.primary&t.no_follow]),('controls',t[t.family=='forced'])]:
        for bench,mode,kind,r in views(y):
            for period in ['equal','w512','w2048','full']:
                a,b=[k+'_'+period+'_' for k in 'AB']
                f=r.dropna(subset=[a+'rule',b+'rule'])
                for tag in ['any','rule','firm']:
                    v=f[a+tag];w=f[b+tag];d=w-v
                    diff=(d!=0)&(f.include=='rated')
                    win=d[diff]*f.delta[diff]
                    rows.append(dict(scope=scope,bench=bench,mode=mode,kind=kind,window=period,tag=tag,total=len(r),n=len(f),tasks=f.uid.nunique(),
                            A=v.sum(),B=w.sum(),both=(v*w).sum(),A_only=sum(d<0),B_only=sum(d>0),delta_pp=100*d.mean(),
                            p=sign(f,d) if len(d) else None,rated_discord=sum(diff),win=sum(win>0),loss=sum(win<0),
                            p_win=sign(f[diff],win) if len(win) else None))
    h=pd.DataFrame(rows)
    for scope in ['order','primary','picked_conflict']:
        ix=h[(h.scope==scope)&(h.window=='equal')&(h.tag=='rule')&(h.kind!='unknown')].p.dropna().sort_values()
        h.loc[ix.index,'holm']=(ix*np.arange(len(ix),0,-1)).cummax().clip(upper=1)
    save(h,'screen.csv')
    rng=np.random.default_rng(166)
    balanced=[];tasks=[]
    eligible=t[t.pick&t.conflict&(t.family=='order')&t.A_equal_rule.notna()&(t.bench!='train')]
    for mode in ['all','K','Q']:
        for kind in ['all','Pure','Mixed']:
            y=eligible[(eligible['mode'].eq(mode)|(mode=='all'))&(eligible.kind.eq(kind)|(kind=='all'))]
            h0=y.groupby(['bench','uid'])[['A_equal_rule','B_equal_rule']].mean().reset_index()
            tasks.append(h0.assign(mode=mode,kind=kind))
            for label,domains in [('macro4',['aime','math','lcb','omni']),('without_aime',['math','lcb','omni'])]:
                a=h0[h0.bench.isin(domains)].copy()
                assert a.bench.nunique()==len(domains)
                diff=(a.B_equal_rule-a.A_equal_rule).to_numpy()
                weight=1/a.groupby('bench').uid.transform('size').to_numpy()/len(domains)
                v=weight*diff
                v=v[v!=0]
                flips=rng.choice([-1,1],(50000,len(v)))
                p=(1+sum(abs(flips@v)>=abs(v.sum())-1e-12))/50001
                sims=np.zeros(10000)
                for _,b in a.groupby('bench'):
                    sims+=rng.choice((b.B_equal_rule-b.A_equal_rule).to_numpy(),(10000,len(b))).mean(axis=1)/len(domains)
                lo,hi=np.percentile(100*sims,[2.5,97.5])
                balanced.append(dict(scope=label,mode=mode,kind=kind,tasks=len(a),nonzero=len(v),delta_pp=100*v.sum(),lo=lo,hi=hi,p=p))
    save(pd.concat(tasks),'by_task.csv')
    save(balanced,'balanced.csv')
    print(h.query("scope in ['order','primary'] and window=='equal' and mode=='all' and tag=='rule' and (bench=='all' or kind=='all')").round(4).to_string(index=False))
    save(t.groupby(['bench','family','mode','kind','include']).agg(n=('key','size'),tasks=('uid','nunique'),primary=('primary','sum'),pairs=('pair','nunique')).reset_index(),'inventory.csv')
def evidence():
    events=[];notes={}
    for l in (src/'reading.txt').read_text(encoding='utf8').splitlines():
        if not l:continue
        p,name,stage,marker,comment=l.split('|')
        g,=[g for g in meta.index if g.startswith(p)]
        i=texts[g].find(marker)
        assert i>=0,(name,p,marker)
        j=i+len(marker)
        r=dict(digest=g,uid=meta.at[g,'uid'],name=name,stage=stage,char=i,stop=j,t0=token(g,i),t1=token(g,j-1),marker=marker,
            context=' '.join(texts[g][max(0,i-130):j+140].split()),comment=comment)
        events.append(r)
        assert (g,name) not in notes
        notes[g,name]=r
    save(events,'reading.csv')
    return notes
def shared(notes):
    rows=[];links=[];idx=anc.set_index('num')
    schedule=dict(lines(161,'schedule'))
    for prefix,nums in anchors.items():
        i=min(nums);a=idx.loc[i];name=str(i)
        q=s[s.uid==a.uid]
        for r in q.itertuples():
            found=[]
            for k,g in [('A',r.Adig),('B',r.Bdig)]:
                if not texts[g].startswith(prefix):continue
                end=token(g,len(prefix)-1)
                if end>=getattr(r,k+'_start'):continue
                links.append(dict(key=r.key,side=k,digest=g,seed=i,aliases=' '.join(map(str,nums)),end=end))
                found.append(end)
            if len(found)!=2:continue
            assert found[0]==found[1] and (r.different<0 or r.different>found[0])
            rec=dict(seed=i,aliases=' '.join(map(str,nums)),phrase=prefix[a.char:],end=found[0],issue=a.assessment,
                 timing='before' if found[0]<r.bl else 'inside' if found[0]<r.start else 'later')
            for k,g in [('A',r.Adig),('B',r.Bdig)]:
                label=notes[g,name]
                assert label['t0']>rec['end']
                rec[k+'_stage']=label['stage'];rec[k+'_seen']=label['t0']
                rec[k+'_revision']=int(label['stage'] in ('reject','repair'))
                rec[k+'_repair']=int(label['stage']=='repair')
                rec[k+'_next']=label['comment']
                steps=schedule.get(getattr(r,k+'_sha'))
                if steps:
                    rec[k+'_prefix_done']=max(steps[:rec['end']+1])
                    rec[k+'_block_first']=min(steps[max(r.bl,0):r.start])
                    rec[k+'_evidence_done']=max(steps[label['t0']:label['t1']+1])
                    if rec['timing']=='before':
                        assert rec[k+'_prefix_done']<rec[k+'_block_first']
            rec['open_at_block']=rec['timing']=='before' and all(not rec[k+'_revision'] or rec[k+'_seen']>=r.bl for k in 'AB')
            rec['key']=r.key
            rows.append(rec)
    f=s.merge(pd.DataFrame(rows),on='key',validate='1:1')
    save(f,'shared.csv');save(links,'all_links.csv.gz')
    print('matched',len(f),f.uid.nunique(),f.pair.nunique())
    print(f.groupby(['uid','seed','mode','kind','timing','A_stage','B_stage','outcome']).size().to_string())
    stats=[]
    for scope,y in [('order',f[f.family=='order']),('primary',f[f.primary]),('before',f[f.primary&f.open_at_block]),
                    ('strict',f[f.primary&f.strict]),('pre_strict',f[f.primary&f.strict&f.open_at_block]),('forced',f[f.family=='forced'])]:
        for b,q,k,t in views(y):
            d=t.B_repair-t.A_repair
            stats.append(dict(scope=scope,bench=b,mode=q,kind=k,n=len(t),tasks=t.uid.nunique(),pairs=t.pair.nunique(),different_text=sum(t.Adig!=t.Bdig),
                 both_noticed=sum(t.A_revision*t.B_revision),one_noticed=sum(t.A_revision!=t.B_revision),both_fixed=sum(t.A_repair*t.B_repair),
                 A_only=sum(d<0),B_only=sum(d>0),p=sign(t,d) if len(t) else None,no_follow=t.no_follow.sum()))
    save(stats,'shared_summary.csv')
    print(pd.DataFrame(stats).query("bench=='all'").to_string(index=False))
if __name__=='__main__':
    screen()
    shared(evidence())
    from checks import run
    run(save)
    (out/'sources.json').write_bytes(js.dumps(refs,option=js.OPT_INDENT_2))

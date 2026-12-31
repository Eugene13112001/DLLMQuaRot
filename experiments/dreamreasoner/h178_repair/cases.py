"""Review of confirmed premises, extensions and explicit counterchecks."""
from extract import *
from fractions import Fraction
from math import prod
from itertools import product
readout=lambda n:pd.read_csv(O/n,dtype={'key':str})
a=readout('all_pairs.csv.gz')
m=readout('manual.csv').query('admissible')
b=readout('both_claims.csv')
c=readout('alias_review.csv')
# Keep both versions of a tetrahedron error under a single definition.
addition=c[c.seed.eq(118)&~c.matched]
eq=b[(b.uid=='aime/2050')&b.label.eq('16+162=188')]
assert len(addition)==9 and len(eq)==17
for g in set(eq.Adig)|set(eq.Bdig):
    draft=texts[g].split('</think>')[0]
    assert '178' not in draft and draft.count('188')>=2
for g in set(a[a.key.isin(addition.key)].Adig)|set(a[a.key.isin(addition.key)].Bdig):
    assert '41 - 80 + 89 = 40' in texts[g] and '128 sqrt(10)' in texts[g]
# Validate exclusions against the actual statements rather than treating truncated numbers as wrong.
screen=[]
for r in b.itertuples():
    if r.type=='answer':reason='candidate answer, not an intermediate premise'
    elif r.uid=='aime/72':reason='unfinished number, e.g. 104,? then 104976'
    elif r.uid=='aime/2032':reason='already corrected to 11118 before fork'
    elif r.uid=='aime/65':reason='second error on same pair, formula counted first'
    else:reason='included as intermediate sum'
    if r.uid=='aime/2032':
        for s in 'AB':
            g=getattr(r,s+'dig')
            i=texts[g].index('11118',texts[g].index('11124?'))
            assert max(times(getattr(r,s+'key'))[:token(g,i+4)+1]) < getattr(r,s+'n')
    screen.append(dict(key=r.key,uid=r.uid,label=r.label,reason=reason))
save(screen,'screen.csv')
labels=m[['key','seed','phrase','issue','timing','A_stage','B_stage','A_seen','B_seen','A_next','B_next','end']].copy()
labels['source_label']='H166'
extra=[]
for item,seed in [(addition,118),(eq,2050)]:
    for r in item.itertuples():
        row=a[a.key==r.key].iloc[0]
        if seed==118:
            msg='The same 1/12 formula is applied without the missing factor sqrt(2).'
            phrase=r.phrase
            text=texts[row.Adig];end=token(row.Adig,text.index(phrase)+len(phrase)-1)
        else:
            msg='The incorrect sum 188 survives subsequent checks. Expected 178.'
            end=r.pos_A;phrase=r.label
        for s in 'AB':assert max(times(row[s+'key'])[:end+1])<row[s+'n']
        extra.append(dict(key=r.key,seed=seed,phrase=phrase,issue=msg,end=end,source_label='alias' if seed==118 else 'arithmetic',
                  timing='before' if end<row.bl else 'inside',A_stage='keep',B_stage='keep',A_next=msg,B_next=msg))
labels=pd.concat([labels,pd.DataFrame(extra)],ignore_index=True)
assert labels.key.is_unique
x=labels.merge(a,on='key',validate='1:1')
pi=read(160,'pairs_input.csv.gz').set_index('id')
x['repairA']=x.A_stage.eq('repair').astype(int)
x['repairB']=x.B_stage.eq('repair').astype(int)
x['one_repair']=x.repairA.ne(x.repairB).astype(int)
x['both_keep']=x.A_stage.eq('keep')&x.B_stage.eq('keep')
x['no_reset']=1-x.reset
x['changed_block']=1-x.same_block
x['mixed']=x.kind.eq('Mixed').astype(int)
x['same_final_grade']=x.delta.eq(0)
x['clean']=(x.A_loop+x.B_loop+x.A_cap+x.B_cap==0)&x.both_end.eq(1)
x['route']=x.Asource+'->'+x.Bsource
x['first_block']=np.where(x.different>=0,(x.different-x.bl)//32,-1)
x['direct']=x.no_reset.eq(1)&x.changed_block.eq(1)
x['early']=x.bl.lt(512)
x['uses_teacher_B']=x.ref.eq('B')
x['grade_flip']=x.delta.abs().eq(1)
assert x.identical_input.eq(1).all()
timeline=[];frames=[]
for r in x.itertuples():
    pr=pi.loc[r.id]
    data=dict(key=r.key)
    for k in ['a_initial','a_written','b_initial','b_written','bf_a','bf_b']:
        data[k]=tok.decode([int(pr[k])]) if pd.notna(pr[k]) else ''
    for s in 'AB':
        k=getattr(r,s+'key');h=getattr(r,s+'_sha');n=getattr(r,s+'n')
        tt=times(k);g=getattr(r,s+'dig')
        old=by.get(k,empty)
        data[s+'block']=view(h,r.bl,r.bl+32)
        data[s+'first_context']=view(h,r.different-15,r.different+85) if r.different>=0 else ''
        data[s+'end']=view(h,max(0,min(getattr(r,s+'_start'),meta.at[g,'draft'])-84),min(getattr(r,s+'_start'),meta.at[g,'draft']))
        ins=old[old.n.gt(n)&old.block.eq(r.bl)]
        data[s+'later_edits']=int(ins.edit.sum())
        data[s+'later_gates']=int(ins.gate.sum())
        if r.different>=0 and r.different<min(len(tt),len(seq[h])):
            when=tt[r.different]
            data[s+'different_n']=int(when)
            data[s+'first_token']=tok.decode([seq[h][r.different]])
            assert when>=n
            data[s+'edits_to_first']=int(old[old.n.gt(n)&old.n.le(when)].edit.sum())
        ids,ts=block(k,r.bl)
        for f in range(n,int(ts.max())+1):
            ix=np.flatnonzero(ts==f);j=old[old.n.eq(f)]
            mask=(ts<=f)&(ts>0)
            frames.append(dict(key=r.key,side=s,offset=f-n,pass_n=f,
                    indices=' '.join(map(str,ix)),tokens=json.dumps([tok.decode([int(ids[i])]) for i in ix],ensure_ascii=False),
                    filled=''.join(tok.decode([int(ids[i])]) if flag else '□' for i,flag in enumerate(mask)),
                    edit=int(j.edit.sum()),gate=int(j.gate.sum()),teacher=int(j.known.sum()),
                    P=j.P.iloc[0] if len(j) else None,T=j['T'].iloc[0] if len(j) else None))
    timeline.append(data)
x=x.merge(pd.DataFrame(timeline),on='key',validate='1:1')
x['later_edits']=x.Alater_edits+x.Blater_edits
save(x,'cases.csv')
save(frames,'fork_steps.csv.gz')
print(x.groupby(['source_label','mode','kind']).agg({'key':'size','pair':'nunique','uid':'nunique','one_repair':'sum','direct':'sum'}))
print(x[x.one_repair.eq(1)][['key','ref','kind','uid','reset','rejoin_steps','Afirst_token','Bfirst_token','Aedits_to_first','Bedits_to_first','later_edits']].to_string(index=False))
# Locate the actual decisions and check arithmetic independently. These excerpts are descriptive.
marks={
'1425':[['not correct','(68)/2 = 34','v·w = r = 34','Thus answer 514'],['not correct','√2/12','41 - 80 + 89 = 50','Thus final answer 104']],
'2372':[['no solution in (0, π/2)','k=200','Thus answer 314'],['for k=199','Indeed interval','Thus answer 313']],
'2129':[['Did we miss any factor','5/65','So correct C = 1/13'],['Check steps: product of logs telescopes','529']],
'1421':[['√2/12','Thus final answer 104'],['41 - 80 + 89 = 40','Thus answer 277']],
'300':[['13+22+49+94 = 188'],['13+22+49+94 = 188']]}
milestones=[]
for key,lists in marks.items():
    r=x[x.key.eq(key)].iloc[0]
    for s,ms in zip('AB',lists):
        g=r[s+'dig'];text=texts[g];st=0
        for marker in ms:
            i=text.find(marker,st)
            assert i>=0,(key,s,marker)
            st=i+len(marker)
            t0=token(g,i);t1=token(g,st-1)
            w=int(max(times(r[s+'key'])[t0:t1+1]))
            assert w>r[s+'n'],(key,s,marker)
            milestones.append(dict(key=key,uid=r.uid,side=s,marker=marker,t0=t0,t1=t1,done=w,
               block_delta=(t0-r.bl)//32,context=' '.join(text[i-48:st+78].split())))
save(milestones,'evidence.csv')
assert Fraction(80+89-41,2)==64 and 41-80+89==50
det=lambda r:41*(80*89-r*r)-16*(16*89-25*r)+25*(16*r-80*25)
assert det(64)==102400 and det(34)==198940 and Fraction(det(64),36)==Fraction(2*32*50*128,144)
assert prod(Fraction(k+1,k+2) for k in range(4,64))==Fraction(1,13)
assert 13+22+49+94==16+162==178 and 57099-3*15327==11118
assert 150-1-5-5==139 and 5*(18-11)-3*11==2
print('Cases',len(x),'tasks',x.uid.nunique(),'pairs',x.pair.nunique(),'direct',x.direct.sum(),'unchanged',x.same_block.sum())
print('isolated among divergent repairs',x[x.one_repair.eq(1)].no_follow.sum())
(O/'case_inputs.json').write_text(json.dumps(manifest,indent=2))

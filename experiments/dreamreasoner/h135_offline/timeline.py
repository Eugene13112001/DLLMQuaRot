"""Time to first forecast change, to the final leader and to actual unmasking."""
from pathlib import Path
import orjson as js,gzip,pandas as pd,numpy as np
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,low_memory=False)
def lines(n):return map(js.loads,gzip.open(D/n))
def save(x,k):pd.DataFrame(x).to_csv(D/k,index=False,lineterminator='\n',float_format='%.14g',compression={'method':'gzip','mtime':0} if k.endswith('.gz') else None)
d=read('inputs.csv')
paths={i:(a,b) for i,a,b in lines('blocks.jsonl.gz')}
events=[];long=[]
def chain(path,pos,i,side,arm,control=False):
    v=[];pre=0
    for j,(h,t,p,c,w,q) in enumerate(path):
        k=h.index(pos);v.append(t[k]);write=w[c.index(pos)] if pos in c else None
        edit=int(set(c)!=set(q) or any(t[h.index(u)]!=val for u,val in zip(c,w)))
        long.append(dict(id=i,control=int(control),arm=arm,side=side,pos=pos,time=j,leader=t[k],prob=p[k],write=write,masks=len(h),edit=edit))
        if write is not None:break
        if j:pre+=edit
    assert write is not None and j>=1
    diff=[k for k in range(1,len(v)) if v[k]!=v[k-1]]
    first=diff[0] if diff else 0
    last=diff[-1] if diff else 0
    ret=int(any(y==v[0] for y in v[first+1:])) if first else 0
    phase='stable' if not first else 'immediate' if first==1 else 'late'
    return dict(wait=j,first=first,last=last,phase=phase,bin='never' if not first else '1' if first==1 else '2' if first==2 else '3-4' if first<=4 else '5+',
                turns=len(diff),returned=ret,initial=v[0],forecast=v[-1],written=write,forced=int(v[-1]!=write),
                changed=int(write!=v[0]),at_write=int(first==j),prior_edits=pre,
                pattern=phase if not first else phase+('_back' if v[-1]==v[0] else '_different'))
def add(i,prefix,v):i.update({prefix+'_'+k:x for k,x in v.items()})
for r in d.itertuples():
    l,h=paths[r.id];a,b=r.A,r.B
    assert l[0][:3]==h[0][:3] and l[0][3]==[a] and h[0][3]==[b]
    if r.source in ('historical','H131','H94'):assert l[0][5]==h[0][5]==[a]
    out={'id':r.id}
    add(out,'a',chain(h,a,r.id,'a','B'));add(out,'b',chain(l,b,r.id,'b','A'))
    assert l[0][4]==[out['a_initial']] and h[0][4]==[out['b_initial']]
    assert not out['a_forced'] and not out['b_forced']
    com=lambda steps:{k:v for h,t,p,c,w,q in steps for k,v in zip(c,w)}
    assert int(com(l)!=com(h))==r.local
    out['joint']=out['a_phase']+'_'+out['b_phase']
    out['earliest']=min([y for y in (out['a_first'],out['b_first']) if y] or [0])
    out['timing']='stable' if not out['earliest'] else 'immediate' if out['earliest']==1 else 'late'
    out['pending']=int(min(out['a_wait'],out['b_wait'])>=2)
    events.append(out)
g=d.merge(pd.DataFrame(events),on='id',validate='1:1')
a=read('audit128.csv').merge(g,on='id',validate='1:1',suffixes=('_old',''))
for s in ['a','b']:
    assert (a[s+'_delay']==a[s+'_wait']).all() and (a[s+'_changed_old']==(a[s+'_first']==1)).all()
    assert (a[s+'_ever']==(a[s+'_first']>0)).all() and (a[s+'_rev']==a[s+'_changed']).all() and (a[s+'_turns_old']==a[s+'_turns']).all()
z=read('audit134.csv').merge(g[g.row.notna()],on='row',validate='1:1',suffixes=('_old',''))
assert len(z)==133 and (z.delta==z.delta_old).all()
for s in ['a','b']:assert (z['wait_'+s]==z[s+'_wait']).all() and (z['commit_'+s+'_changed']==z[s+'_changed']).all()
g['outcome']=g.delta.map({1:'gain',-1:'loss',0:'tie'}).fillna('ungraded')
g['review']=g.row.isin(z[z.review==1].row).astype(int)
g['main']=((g.primary==1)&g.source.isin(['historical','H131'])&g.delta.notna()).astype(int)
g['wide']=g.id.isin(g[g.source.isin(['historical','H131','H94'])&g.delta.notna()].assign(ctrl=lambda z:z.source.eq('H94')).sort_values(['ctrl','primary','exact','free','id'],ascending=[False,False,False,False,True]).drop_duplicates('state').id).astype(int)
assert g.query('main==1').state.is_unique and g.query('wide==1').state.is_unique
save(g,'timing.csv')
control={}
for u in lines('control.jsonl.gz'):
    i=u['id'];r=g[g.id==i].iloc[0];arm=u['arm'];s='a' if arm in 'BC' else 'b'
    rec=control.setdefault(i,dict(id=i,uid=r.uid,mode=r['mode'],kind=r.kind,ref=r.ref))
    v=chain(u['steps'],r.A if s=='a' else r.B,i,s,arm,True)
    rec[arm]=u['grade'];add(rec,arm,v)
    if arm in 'AB':
        assert rec[arm]==r['gold'+arm]
        rec[arm+'_same']=int(all(v[k]==r[s+'_'+k] for k in ('first','last','wait','written','forecast','turns')))
for r in control.values():
    for k,j in [('B','C'),('A','E')]:
        assert r[k+'_wait']==r[j+'_wait'] and r[k+'_first']==r[j+'_first'] and r[k+'_forecast']==r[j+'_forecast']
        assert r[j+'_written']==r[k+'_initial']
    for k,j in ['BA','BC','EA','CE','CA','BE']:r[k+'-'+j]=r[k]-r[j]
    assert r['B-A']==r['B-C']+r['C-E']+r['E-A']
save(list(control.values()),'controlled.csv')
save(long,'token_history.csv.gz')
print('Primary',len(g.query('main==1')),'expanded',g.wide.sum(),'events',len(long))
print(pd.crosstab(z.query('current_clean==1').joint,z.query('current_clean==1').delta))
print(pd.DataFrame(control.values())[['A_same','B_same']].sum())

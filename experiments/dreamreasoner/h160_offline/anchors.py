from stats import *
from collect import tk
from analysis import main,c,strata,read
from derive import a,vec
def dec(x):return tk.decode([int(i) for i in x],skip_special_tokens=False)
def anchors():
 v=get(src(159,'observed.csv.gz'))
 u=get(src(159,'fullpairs.csv.gz'))
 h=np.load(src(159,'links.npz'));t=pd.DataFrame(dict(h))
 ex=get(src(159,'extra.csv.gz')).set_index('idx')
 key=['key','n','L','R']
 ix=u.merge(v[key].reset_index(),on=key,how='left',validate='m:1')['index']
 rows=[]
 for i,r in u.iterrows():
  g=t.iloc[int(ix[i])] if pd.notna(ix[i]) else ex.loc[i]
  for k,s in [('A','b'),('B','a')]:
   rr=a.loc[(r.id,k)];pos=r[s.upper()];side='L' if pos==r.L else 'R'
   for layer in [8,17,26,35]:
    if not g.prior:continue
    j=int(g[side+'_pos'+str(layer)]);tok=int(g[side+'_id'+str(layer)])
    assert j<r.bl
    ok=j>=0 and vec[rr.sha][j]==tok
    rows.append(dict(id=r.id,arm=k,layer=layer,aligned=ok,index=j,match=int(tok==rr.new and ok and rr.change==1),old_match=int(tok==rr.old),sim=g[side+'_sim'+str(layer)],token=tok))
 h=pd.DataFrame(rows)
 save(h,'aligned.csv.gz');q=[]
 for layer,b in h.groupby('layer'):
  for high in [False,True]:
   s=main.merge(b[b.arm=='A'].drop(columns=['arm']),on='id').merge(b[b.arm=='B'].drop(columns=['arm']),on='id',suffixes=('_A','_B'))
   s=s[s.aligned_A&s.aligned_B]
   side=lambda k:s['match_'+k]*((s['sim_'+k]>.95) if high else 1)
   val=side('B')-side('A')
   s=s[val!=0].copy();s['win']=val*s.delta;s['risk']=val*s.loop_delta
   for group,b1 in strata(s):
    if not len(b1):continue
    q.append(dict(layer=layer,high=high,group=group,n=len(b1),tasks=b1.uid.nunique(),evaluated=b1.win.count(),gain=(b1.win==1).sum(),loss=(b1.win==-1).sum(),loop_only=(b1.risk==1).sum(),loop_other=(b1.risk==-1).sum(),p=sign(b1.uid,b1.win).get('p')))
 save(adjust(pd.DataFrame(q),['high']),'aligned_tests.csv')
 Path('anchor_sources.json').write_text(json.dumps(refs,indent=2))
 print(get('aligned_tests.csv').query('layer==35 and high==False').to_string(index=False),flush=True)
def snippets():
 out=[];extra=[];v=read('comparisons')
 for _,r in v[(v.cohort=='primary')&(v.rule=='return4')].iterrows():
  extra.append((r,r.returns,False))
 for _,r in c.iterrows():extra.append((r,'B',True))
 for r,k,ctrl in extra:
  j='B' if k=='A' else 'A'
  f=lambda s:r[k+'_'+s]
  x=vec[f('sha')];y=vec[r[j+'_sha']];pos=int(f('pos'));prev=int(f('ref'))
  changed=f('change')==1
  token=dec([f('new')]);old=dec([f('old')])
  ref=dec(x[max(0,prev-15):prev+16]) if prev>=0 else ''
  period=int(f('period'));start=int(f('start'));dist=start-pos if period else None
  offset=int(f('offset'));span=int(f('span'))
  shorter=False
  if span:
   offset=min(offset,span-1)
   pat=x[pos-offset:pos-offset+span]
   assert pat==x[prev-offset:prev-offset+span]
   if period:
    shorter=any(x[j:j+4]==x[l:l+4] for j in range(pos-offset,pos-offset+span-3) for l in range(start,min(start+period,len(x)-3)))
  else:pat=[]
  end=r.delta if ctrl else r.gain
  out.append(dict(id=int(r.id),case=str(r.key),uid=r.uid,mode=r['mode'],kind=r.kind,controlled=int(ctrl),anchor=k,returned=int(span>=4 and f('old_span')<4 and changed),pos=pos,previous=prev,span=span,phrase=dec(pat),old=old,new=token,old_span=f('old_span'),delta=end,first=ref,here=dec(x[max(0,pos-20):pos+24]),other=dec(y[max(0,pos-20):pos+24]),tail=dec(x[-100:]),other_tail=dec(y[-100:]),period=period,other_period=int(r[j+'_period']),cap=int(f('cap')),other_cap=int(r[j+'_cap']),lag=dist,fragment_in_cycle=int(shorter) if period else None,score=r['grade'+k],other_score=r['grade'+j]))
 save(out,'casebook.csv.gz')
 q=pd.DataFrame(out).query('controlled==0')
 print(q[q.period>0][['id','lag','period','fragment_in_cycle']].to_string(index=False))
 print(q[q.delta.abs()==1].groupby('delta').agg({'cap':'sum','other_cap':'sum','uid':'nunique','period':lambda x:(x>0).sum()}))
if __name__=='__main__':anchors();snippets()

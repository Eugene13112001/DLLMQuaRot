"""Trace pre-write decisions and validate controlled writes one by one."""
from pathlib import Path
import pandas as pd,numpy as np,orjson,os,gzip,hashlib,json
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
os.chdir(D)
hashes={}
def src(n,k):
 root=D.parent/f'h{n}_offline'
 f=root/k
 sha=hashlib.sha256(f.read_bytes()).hexdigest()
 assert sha=={s[66:]:s[:64] for s in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}[k]
 hashes[f'H{n}/{k}']=sha
 return f
def write(rows,f):
 pd.DataFrame(rows).to_csv(f,index=False,float_format='%.13g',lineterminator='\n',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
def lines(k):return map(orjson.loads,gzip.open(src(137,k+'.jsonl.gz')))
def get(k):return pd.read_csv(src(137,k+'.csv'),keep_default_na=False)
def collect():
 s=pd.read_csv(src(152,'all.csv.gz')).set_index('id')
 delays=pd.read_csv(src(137,'delays.csv.gz'),keep_default_na=False)
 vocab=orjson.loads(src(137,'vocab.json').read_bytes())
 out=[];steps=[];ctrl={}
 for i,x,y in lines('blocks'):
  r=s.loc[i]
  assert x[0][:3]==y[0][:3]
  if r.source=='H94':ctrl[i,'A']=x;ctrl[i,'B']=y
  for side,z,j,other,sign in [('a',y,r.A,r.B,1),('b',x,r.B,r.A,-1)]:
   assert z[0][3]==[other]
   init=dict(zip(*z[0][:2]));old=init[j]
   committed={};seq=[];tags=[]
   for lag,(h,t,p,c,w,q) in enumerate(z):
    assert set(h)==set(init)-set(committed) and j in h
    ix=h.index(j);value=t[ix]
    if lag:
     last=dict(zip(z[lag-1][3],z[lag-1][4]))
     tags.append(dict(id=i,side=side,lag=lag,old=old,prev=seq[-1],value=value,prob=p[ix],
       count=len(last),context_n=len(committed),near=int(any(abs(o-j)==1 for o in last)),
       takes_old=int(old in last.values()),takes_old_next=int(any(abs(o-j)==1 and v==old for o,v in last.items())),
       new_content=int(any(init[o]!=v for o,v in last.items())),change=int(seq[-1]!=value),
       writes_now=int(j in c),added=json.dumps(last,separators=(',',':'))))
    seq.append(value)
    if j in c:
     assert value==w[c.index(j)]
     break
    committed.update(zip(c,w))
   assert lag and j in c and value==r[side+'_written'] and old==r[side+'_initial']
   last_flip=max([l for l in range(1,len(seq)) if seq[l]!=seq[l-1]] or [0])
   first=next((k for k,v in enumerate(seq) if v!=old),0)
   changed=value!=old
   phase=('immediate' if lag==1 else 'held' if last_flip==1 else 'replaced' if first==1 else 'late') if changed else ('return' if first else 'stable')
   bf=r['bf_'+side]
   steps.extend(tags)
   out.append(dict(id=i,side=side,uid=r.uid,mode=r['mode'],kind=r.kind,state=r.state,bl=r.bl,step=r.step,pick=r.pick,conflict=r.conflict,
     strict=r.strict,no_follow=r.no_follow,source=r.source,ref=r.ref,pos=j,other=other,old=old,new=value,old_text=vocab[str(old)],new_text=vocab[str(value)],
     partner=init[other],wait=lag,first=first,last_flip=last_flip,after_flip=lag-last_flip if changed else None,
     extra_after=sum(v['count'] for v in tags[last_flip:]) if changed else None,context_n=len(committed),
     moved=int(old in committed.values()),new_content=int(any(init[k]!=v for k,v in committed.items())),
     right_context=int(other>j),p0=z[0][2][z[0][0].index(j)],p1=tags[0]['prob'],pw=tags[-1]['prob'],
     first_consumed=tags[first-1]['takes_old'] if first else None,first_near=tags[first-1]['near'] if first else None,
     first_trigger=tags[first-1]['added'] if first else None,first_new=tags[first-1]['new_content'] if first else None,
     early=int(seq[1]!=old),changed=int(changed),phase=phase,at1=seq[1],bf=bf,
     bf_motion='unknown' if pd.isna(bf) else 'same' if not changed else 'away' if bf==old else 'toward' if bf==value else 'other',
     now_grade=r.goldA if side=='a' else r.goldB,delay_grade=r.goldB if side=='a' else r.goldA,delayed_minus_now=sign*r.delta))
 e=pd.DataFrame(out)
 double=e.merge(delays,on=['id','side'],validate='1:1',suffixes=['','_old'])
 for k in ['old','new','uid','mode','kind','wait','first','changed','bf_motion']:
  assert (double[k]==double[k+'_old']).all(),k
 assert len(double)==len(delays)==7340
 write(e,'directions.csv.gz');write(steps,'steps.csv.gz')
 a=get('arms').set_index(['id','arm'])
 w={(i,k):v for i,k,v in lines('suffix')}
 z={(r['id'],r['arm']):r for r in lines('control')}
 tk=Tokenizer.from_file(str(src(100,'tokenizer.json')))
 results=[];texts=[]
 for r in get('controls_annotated').itertuples():
  i,j,k,f,u=r.id,r.pos,r.natural,r.forced,r.wait
  path=z[i,k]['steps'];forced=z[i,f]['steps']
  assert z[i,k]['prefix']==z[i,f]['prefix'] and path==ctrl[i,k]
  assert path[:u]==forced[:u] and path[u][:4]==forced[u][:4] and path[u][5]==forced[u][5]
  def written(p):return dict(zip(p[u][3],p[u][4]))
  assert written(forced)=={**written(path),j:r.old} and written(path)[j]==r.new
  v,b=w[i,k],w[i,f]
  assert v[j]==r.new and b[j]==r.old and (r.changed or v==b)
  assert len(v)==a.loc[(i,k),'n']-r.bl and len(b)==a.loc[(i,f),'n']-r.bl
  nxt=next((o for o,(x,y) in enumerate(zip(v,b)) if x!=y and o!=j),None)
  assert sum(v[o:o+1]!=b[o:o+1] for o in range(32) if o!=j)==r.n_diff
  assert r.effect==a.loc[(i,k),'score']-a.loc[(i,f),'score']
  group='loss' if r.effect<0 else 'gain' if r.effect>0 else 'kept' if r.grade_f else 'failed'
  results.append(dict(id=i,side=r.side,case=str(i)+r.side,arm=k,forced=f,group=group,natural_ok=r.grade_n,forced_ok=r.grade_f,effect=r.effect,
    n_reason=r.natural_reason,f_reason=r.forced_reason,n_prediction=a.loc[(i,k),'pred'],f_prediction=a.loc[(i,f),'pred'],gold=a.loc[(i,k),'gold'],
    n_sha=a.loc[(i,k),'sha'],f_sha=a.loc[(i,f),'sha'],n_repeat=r.repeat_n,f_repeat=r.repeat_f,others=r.n_diff,next_difference=nxt,
    n_len=len(v),f_len=len(b),cue=r.first_cue,context=r.context))
  for arm,tokens in [(k,v),(f,b)]:
   texts.append(dict(id=i,arm=arm,bl=r.bl,position=j,ids=tokens,text=tk.decode(tokens),before=a.loc[(i,arm),'before'],after=a.loc[(i,arm),'after']))
 res=pd.DataFrame(results).merge(e,on=['id','side'],validate='1:1')
 assert len(res)==74
 write(res,'controls.csv')
 Path('continuations.jsonl.gz').write_bytes(gzip.compress(b''.join(orjson.dumps(row)+b'\n' for row in texts),mtime=0))
 Path('inputs.json').write_text(json.dumps(hashes,indent=2))
 print('states',e.state.nunique(),'directions',len(e),'steps',len(steps),'controlled',len(res))
 print(pd.crosstab([res.kind,res.phase],res.group))
if __name__=='__main__':collect()

from extract import *
from readers import parse,raw_parts
def clean(ctx,eq,x,y):
 # Secondary conservative check. Keep raw candidates in full, inspect a less ambiguous subset.
 a,_,b=ctx.partition(eq)
 after=b.lstrip(' \t');before=a.rstrip(' \t')
 if max(x,y)<10 or min(x,y)<1:return False
 if re.search(r'(?i)mod\b|modulo|≡|≈|congruen|GF\(|xor|\\pmod|\\bmod|\\equiv|\\approx|≈|√',ctx):return False
 if re.match(r'[,\.]\s*[?….,0-9]|[?…]|\\[a-zA-Z]|[<>≤≥±%°π]',after):return False
 if re.search(r'[π±]|\\(?:sqrt|pm|mp)$',before[-1:]):return False
 if re.search(r'[\d,.]\s*[+*×/−-]\s*$',before):return False
 return True
def run(part):
 e=get(part+'_equations.csv.gz')
 e['code']=e.uid.str.contains('code/')
 ix={k:g.to_dict('records') for k,g in e.groupby('key')}
 catalog=get(part+'_catalog.csv').set_index('key')
 events=defaultdict(dict)
 for r in get(part+'_checks.csv.gz').itertuples():events[r.key][int(r.n)]=r
 out=[];wait=[];path=[]
 for key,raw in raw_parts(part,ix):
  assert sha(raw)==catalog.at[key,'sha']
  req=defaultdict(list)
  for r in ix[key]:req[r['b']].append(r)
  blocks=defaultdict(list)
  for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
   q=js.loads(line)
   if (q[0] if type(q)==list else q['block']) in req:
    blocks[parse(q)[0]].append((n,*parse(q)))
  for b,rows in req.items():
   steps=blocks[b];ids=[-1]*32;times=[0]*32;forecast={}
   for n,_,s,c,h,t,p,w in steps:
    forecast[n]={j:(tok,prob) for j,tok,prob in zip(h,t,p)}
    for l,j in enumerate(c):
     ids[j]=w[l] if w is not None else t[h.index(j)];times[j]=n
   text=string(ids);bounds=list(itertools.accumulate(len(dec(t)) for t in ids))
   for r in rows:
    a=r['L'];m=rx.match(text,bounds[a-1] if a else 0)
    if not m or m.group()!=r['equation']:
     m=next(m for m in rx.finditer(text) if m.group()==r['equation'] and bisect.bisect_right(bounds,m.start())==a)
    def slot(i):return bisect.bisect_right(bounds,i)
    rhs=list(range(slot(m.start(4)),slot(m.end(4)-1)+1))
    ops=[slot(j) for g in [1,3] for j in range(*m.span(g))]
    last=max(times[j] for j in ops)
    t0=r['n'];strict=not r['code'] and clean(r['context'],m.group(),r['x'],r['y'])
    eqpos=slot(text.index('=',m.start()))
    assert min(times[j] for j in rhs)==t0 and int(last>t0)==r['late_operand']
    label='before' if last>t0 else 'after' if last<t0 else 'tie'
    rr=r['R']
    r.update(clean=strict,timing=label,end=rr>=24,first_rhs=rr==rhs[0],operand_gap=last-t0,equal_visible=times[eqpos]<t0,
      sequence_ops=' '.join(str(times[j]-t0) for j in ops),sequence_result=' '.join(str(times[j]-t0) for j in rhs),
      control_kind=events[key][last].kind if last in events[key] else 'unlabelled',
      pair_links=any(t0 in events[key] and {events[key][t0].L,events[key][t0].R}=={j,rr} for j in ops))
    out.append(r)
    digits=str(r['expected'])
    if len(digits)!=len(rhs) or any(dec(ids[j])!=v for j,v in zip(rhs,m.group(4))):continue
    for j,d in zip(rhs,digits):
     if not d.isdecimal():continue
     for stamp in range(steps[0][0],times[j]+1):
      if j not in forecast[stamp]:continue
      prv,conf0=forecast[stamp][j]
      if stamp==times[j]:nxt=ids[j]
      else:nxt=forecast[stamp+1][j][0]
      group='write' if stamp==times[j] else 'last_operand' if stamp==last else 'operand' if stamp in {times[i] for i in ops} else 'result' if stamp in {times[i] for i in rhs} else 'other'
      path.append(dict(key=key,uid=r['uid'],mode=r['mode'],part=part,b=b,slot=j,n=stamp,clean=strict,duplicate=r['duplicate'],kind=events[key][stamp].kind if stamp in events[key] else 'unlabelled',end=j>=24,
       eq=m.group(),expected=digits,truth=d,prior=dec(prv),post=dec(nxt),delta=int(dec(nxt)==d)-int(dec(prv)==d),p=conf0,
       writes=sum(i==stamp for i in times),equal_visible=times[eqpos]<stamp,delay=times[j]-stamp,rel=stamp-last,group=group,op=m.group(2),r0=t0,truth_before=int(dec(prv)==d)))
     if times[j]<=last:continue
     first,conf=forecast[last][j];following,conf2=forecast[last+1][j]
     w=events[key].get(last)
     wait.append(dict(key=key,uid=r['uid'],mode=r['mode'],part=part,b=b,slot=j,n=last,clean=strict,duplicate=r['duplicate'],kind=r['control_kind'],end=j>=24,
      eq=m.group(),expected=digits,truth=d,prior=dec(first),post=dec(following),written=dec(ids[j]),delta=int(dec(following)==d)-int(dec(first)==d),
      final_delta=int(dec(ids[j])==d)-int(dec(first)==d),p=conf,p2=conf2,other_writes=sum(i==last for i in times)-1,
      visible=layout(ids,times,last,next(i for i in ops if times[i]==last),j),equal_visible=times[eqpos]<last,
      actual_pair=bool(w and j in [w.L,w.R]),delay=times[j]-last))
 assert len(out)==len(e)
 save(path,part+'_path.csv.gz');save(out,part+'_timeline.csv.gz');save(wait,part+'_waiting.csv.gz')
 print(part,len(out),len(wait),flush=True)
if __name__=='__main__':
 for part in ('native','edits'):run(part)

from extract import *
from readers import raw_parts,parse
# Only a visible equals sign, visible operator, and a single missing operand digit.
# For the output, score the first mask after an already visible digit prefix or directly after '='.
pat=re.compile(r'(?<![\d.,·])([\d·]{1,7})[ \t]*([+−*×\-]|\\times\b|\\cdot\b)[ \t]*([\d·]{1,7})[ \t]*=[ \t]*([−-]?\d{0,14})·')
def run():
 cat=pd.concat([get(k+'_catalog.csv') for k in ('native','edits')]).drop_duplicates('sha').set_index('key')
 events=defaultdict(dict)
 for part in ('native','edits'):
  for r in get(part+'_checks.csv.gz').itertuples():
   events[r.key][int(r.n)]=r
 out=[];coverage=[]
 for part in ('native','edits'):
  # Skip I/O for blocks that never had an equals sign. All selection tests below use the partial mask.
  keys={key for key,uid,_,_,blocks,_ in lines(part+'.jsonl.gz') if key in cat.index and not re.search(r'(?:^|/)(?:lcb|code)/',uid) and any('=' in dec(t) for b,ids,times in blocks for t in ids)}
  for key,raw in raw_parts(part,keys):
   c=cat.loc[key]
   assert sha(raw)==c.sha
   count=0
   for b,g in itertools.groupby(enumerate(map(js.loads,gzip.decompress(raw).splitlines()),1),lambda pair:pair[1][0] if type(pair[1])==list else pair[1]['block']):
    block=[(n,*parse(q)) for n,q in g]
    vals=['·']*32
    for i,(n,_,step,ch,h,t,p,w) in enumerate(block):
     writes=[t[h.index(j)] for j in ch] if w is None else w
     if len(ch)==1 and '=' in vals and i+1<len(block) and dec(t[h.index(ch[0])]).isdecimal() and len(dec(t[h.index(ch[0])]))==1:
      text=''.join(vals)
      for m in pat.finditer(text):
       a,op,y,start=m.groups()
       if (a+y).count('·')!=1:continue
       before=text[:m.start()].rstrip(' \t')
       if before and (before[-1] in '+-−/*×÷^\\_{([.≈≠<>√' or re.search(r'\d$|\\(?:times|cdot|pm)$',before)):continue
       if re.search(r'(?i)mod\b|modulo|≡|≈|congruen|GF\(|xor|\\pmod|\\bmod|\\equiv|\\approx|≈|√',text):continue
       bounds=list(itertools.accumulate(map(len,vals)))
       l=bisect.bisect_right(bounds,text.index('·',m.start()));r=bisect.bisect_right(bounds,m.end()-1)
       if ch[0] not in (l,r) or l not in h or r not in h or l>=r:continue
       j=h.index(r);forecast=dec(t[j])
       if not re.fullmatch(r'[0-9]',forecast):continue
       token=dec(t[h.index(l)])
       if not re.fullmatch(r'[0-9]',token):continue
       x1,y1=int(a.replace('·',token)),int(y.replace('·',token))
       if max(x1,y1)<10 or min(x1,y1)<1:continue
       v=str(x1+y1 if op=='+' else x1-y1 if op in '-−' else x1*y1)
       if len(start)>=len(v) or not v.startswith(start.replace('−','-')) or not v[len(start)].isdigit():continue
       if writes[0]!=t[h.index(ch[0])]:continue
       _,_,_,_,hh,tt,pp,_=block[i+1];ix=hh.index(r if ch[0]==l else l)
       following=dec(tt[ix]) if ch[0]==l else forecast;d=v[len(start)]
       act=events[key].get(n)
       ctl=None
       for _,_,_,cc,hs,ts,_,_ in reversed(block[:i]):
        if len(cc)==1 and r in hs and not (bisect.bisect_right(bounds,m.start())<=cc[0]<=r):
         ctl=dec(ts[hs.index(r)]);break
        else:break
       written=next((dec((ww[cc.index(r)] if ww is not None else ts[hs.index(r)])) for _,_,_,cc,hs,ts,_,ww in block[i:] if r in cc),None)
       operand_end=next((dec((ww[cc.index(l)] if ww is not None else ts[hs.index(l)])) for _,_,_,cc,hs,ts,_,ww in block[i:] if l in cc),None)
       out.append(dict(first='left' if ch[0]==l else 'right',p_left=p[h.index(l)],rank_right=1+sum(x>p[j] for x in p),operand_end=operand_end,key=key,uid=c.uid,mode=c['mode'],part=part,b=b,n=n,L=l,R=r,end=r>=24,visible=text,pattern=m.group(),operand=token,result=v,truth=d,prior=forecast,post=following,written=written,
        p=p[j],p2=pp[ix],delta=int(following==d)-int(forecast==d),final_delta=int(written==d)-int(forecast==d),prefix_digits=len(start),
        previous=ctl,prev_delta=None if ctl is None else int(forecast==d)-int(ctl==d),
        kind=act.kind if act else 'unlabelled',actual_pair=bool(act and (l,r)==(act.L,act.R))))
       count+=1
     for j,v in zip(ch,writes):vals[j]=dec(v)
   coverage.append(dict(key=key,rows=count))
   if len(coverage)%300==0:print(len(coverage),len(out),flush=True)
 save(out,'orders.csv')
 save([o for o in out if o['first']=='left'],'prospective.csv')
 save(coverage,'prospective_inventory.csv')
 print('OK',len(coverage),len(out))
if __name__=='__main__':run()

from common import *
import re,bisect
from functools import lru_cache
from tokenizers import Tokenizer
tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
@lru_cache(None)
def dec(i):return tk.decode([i],skip_special_tokens=False) if i>=0 else ''
def string(x):return ''.join(map(dec,x))
# Unsigned integer operands and signed integer results. Reject neighboring terms.
rx=re.compile(r'(?<![\d.,])(\d{1,7})[ \t]*([+−*×\-]|\\times\b|\\cdot\b)[ \t]*(\d{1,7})[ \t]*=[ \t]*([−-]?\d{1,14})(?!\d)')
def eqs(text):
 for m in rx.finditer(text):
  a,b,c,d=m.groups()
  pre=text[:m.start()].rstrip(' \t');post=text[m.end():].lstrip(' \t')
  if pre and (pre[-1] in '+-−/*×÷^\\_{([.≈≠<>' or pre[-1].isdigit() or re.search(r'(?:\\(?:times|cdot|div|frac|pm)|\d[,\.])$',pre)):continue
  if post and (post[0] in '+-−/*×÷^_({%≈≠<>' or re.match(r'[.,]\d|\\(?:times|cdot|div|frac|pm|%|choose)|[a-zA-Z]\d',post) or post[0].isdigit()):continue
  if re.match(r'[a-zA-Z]',text[m.end():]) or re.search(r'[a-zA-Z]',text[m.start()-1:m.start()]):continue
  x,y=int(a),int(c);op='+' if b=='+' else '-' if b in ('-','−') else '*'
  val=int(d.replace('−','-'));correct={'+':x+y,'-':x-y,'*':x*y}[op]
  yield m,x,op,y,val,correct
def tests(txt):
 return re.search(r'\b(?:thus|hence|so|therefore|consequently|implies|must|cannot|works|answer|result|yields|equals|return|conclude|follows)\b|⇒|=>|\\(?:implies|boxed|therefore)\b',txt,re.I) is not None
def flags(layout,Rtext):
 left,mid=layout.split('[L]',1);mid,tail=mid.split('[R]',1)
 digit=bool(re.fullmatch(r'\s*[0-9]+\s*',Rtext))
 same=not re.search(r'[;\n!?]|\.(?:\s|$)',mid)
 after_eq=digit and same and bool(re.search(r'(?<![=<>!])=(?!=)[\d ·.,+-]{0,12}$',mid))
 return dict(digit=digit,logic=tests(Rtext),bridge=same and tests(mid),eq=after_eq,
             cue=same and (tests(Rtext) or tests(mid) or after_eq),same_clause=same)
def layout(ids,times,n,L,R):
 return ''.join('[L]' if j==L else '[R]' if j==R else dec(t) if 0<times[j]<n else '·' for j,t in enumerate(ids))
def scan(part):
 rows=[];eq=[];joined={};skips=Counter()
 for i,(k,u,q,s,blocks,checks) in enumerate(lines(part+'.jsonl.gz')):
  if i%300==0:print(part,i,flush=True)
  by={b:(ids,times) for b,ids,times in blocks}
  assert len(by)==len(blocks)
  gt={n:kind for n,b,step,st,kind,*_ in checks}
  for n,b,step,st,kind,x,f,tx,tf,px,pf,pos,h in checks:
   ids,times=by[b];L,R=sorted([x,f])
   if min(times[L],times[R])!=n or not max(times[L],times[R])>n:
    skips['not_both_recorded']+=1;continue
   if x>f:tx,tf,px,pf=tf,tx,pf,px
   if ids[pos]!=(tx if pos==L else tf):skips['forced_first']+=1;continue
   visible=layout(ids,times,n,L,R)
   lab=flags(visible,dec(tf))
   rows.append(dict(key=k,uid=u,mode=q,src=s,n=n,b=b,step=step,state=st,kind=kind,L=L,R=R,lt=tx,rt=tf,pl=px,pr=pf,masks=h,right_first=pos==R,changed=ids[L]!=tx or ids[R]!=tf,delay=abs(times[R]-times[L]),**lab))
  if 'lcb/' in u or u.startswith('code/'):continue
  seen=set()
  for bi,(b,ids,times) in enumerate(blocks):
   if not any('=' in dec(t) for t in ids):continue
   # Only same-block complete expressions. Use surrounding text across boundaries for guards.
   xx=[dec(t) for t in ids];text=''.join(xx)
   head=string(blocks[bi-1][1][-8:]) if bi else ''
   tail=string(blocks[bi+1][1][:8]) if bi+1<len(blocks) else ''
   bounds=list(itertools.accumulate(map(len,xx)))
   for m,x,op,y,val,corr in eqs(head+text+tail):
    if m.start()<len(head) or m.end()>len(head)+len(text):continue
    def slots(g):
     a,c=m.span(g)
     return list(range(bisect.bisect_right(bounds,a-len(head)),bisect.bisect_right(bounds,c-1-len(head))+1))
    operands=slots(1)+slots(3);lhs=operands+slots(2);rhs=slots(4)
    if min(times[j] for j in lhs+rhs)<=0 or set(lhs)&set(rhs):continue
    first=min(rhs,key=lambda j:times[j]);n=times[first];last=max(times[j] for j in lhs)
    tag=(x,op,y,val)
    eq.append(dict(key=k,uid=u,mode=q,src=s,b=b,n=n,x=x,op=op,y=y,value=val,expected=corr,error=int(val!=corr),equation=m.group(),L=min(lhs),R=first,
     late_operand=int(max(times[j] for j in operands)>n),pending=sum(times[j]>n for j in lhs),gap=last-n,kind=gt.get(n,'unlabelled'),duplicate=tag in seen,
     context=head[-22:]+text+tail[:15],before=''.join('·' if j==first else xx[j] if 0<times[j]<n else '·' for j in range(32)),sequence=' '.join(str(times[j]-n) for j in range(min(lhs),max(rhs)+1))))
    seen.add(tag)
 save(rows,part+'_checks.csv.gz');save(eq,part+'_equations.csv.gz')
 print('OK',part,len(rows),len(eq),skips,flush=True)
if __name__=='__main__':scan(sys.argv[1])

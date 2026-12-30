from core import *
# Only complete, flat integer equalities. Never evaluate generated code.
rx=re.compile(r'(?<![\w.+*/^×−=–-])(?P<x>[1-9]\d{0,6}(?:[ \t]*[+\-*×−][ \t]*[1-9]\d{0,6}){1,14})[ \t]*=[ \t]*(?P<y>\d{1,9})(?![\w^√+*/×=–−-]|\.\d)')
def scan(s):
 for m in rx.finditer(s):
  pre=s[max(0,m.start()-22):m.start()].rstrip()
  post=s[m.end():m.end()+45].lstrip()
  if re.search(r'(?:\d,|\\frac\{\d+\}\{|[\\]+|[0-9]\s*[*=/+-]\s*[-+])$',pre) or re.match(r',\d|\.?\d|mod|\\|[<>]|[a-zA-Z]|\.\.\.',post) or len(m['y'])<2:continue
  if re.search(r'(?:[+\-×*/^−√%≤≥<>({\]\d]|\\(?:cdot|times|frac|sqrt))$',pre) or re.match(r'[+*/=^%({×−-]|\\(?:cdot|times|frac|sqrt|pmod)|mod\b|[a-z]\b',post):continue
  expr=re.sub(r'\s','',m['x']).replace('−','-').replace('×','*')
  y=int(m['y'])
  a=sum(math.prod(map(int,k.split('*'))) for k in expr.replace('-','+-').split('+'))
  yield dict(expr=expr,stated=y,true=a,wrong=int(a!=y),start=m.start(),rhs=m.start('y'),at=m.end()-1,phase='draft' if m.start()<s.find('</think>') else 'answer',quote=m[0],context=' '.join(s[max(0,m.start()-45):m.end()+41].split()))
if __name__=='__main__':
 keys=set(u.loc[(u.A_loop+u.B_loop)==0,['Adig','Bdig']].values.ravel())
 rows=[dict(digest=g,**m) for g,s in T.items() if g in keys for m in scan(s)]
 save(rows,'equations.csv.gz')
 a=pd.DataFrame(rows)
 print(len(keys),len(a),a.wrong.sum())

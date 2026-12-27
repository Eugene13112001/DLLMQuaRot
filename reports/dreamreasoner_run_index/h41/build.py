from pathlib import Path
read=lambda n:Path(n).read_text(encoding='utf-8-sig')
p=read('../h39/analysis.py')
p=p[:p.index('EPS=.001')]+'EPS=.001\n'
p=p[:p.index('L=Path')]+"R=Path('h39_offline_20261222_211407_LZTTym.zip')\n"+p[p.index('M=['):]
p=p[:p.index('def norm')]+p[p.index('def audit'):]
p=p[:p.index(' lb=L.')]+" print('H35 SHA256',digest,'seed',seed,'bootstrap',B,'sign flips',P,sys.version,np.__version__)\n"+p[p.index(' data=[]'):]
p=p[:p.index("   meta['bf_length']")]+p[p.index('   c=defaultdict'):]
p=p.replace("    raw.write","    events[-1].update(details(x,h,qp,p,a,l,v))\n    raw.write").replace(" save('events',events)\n",'')
p=p.replace("digest=sha(zpath.read_bytes())","\n with zpath.open('rb') as src:digest=hashlib.file_digest(src,'sha256').hexdigest()")
p+=read('extra.py')
compile(p,'analysis.py','exec')
Path('analysis.py').write_bytes(p.encode())
s=read('../h40/H40_Offline_ext1.txt')
a=s[:s.index('import os,io')];b=s[s.index('\nPY40\n'):]
def rename(t):return t.replace('h40_offline','h41_offline').replace('PY40','PY41').replace('H40 CPU','H41 CPU').replace('END40','END41').replace('ZIP40','ZIP41')
s=rename(a)+p.rstrip()+rename(b)
Path('H41_Offline_ext1.txt').write_bytes(s.encode('ascii'))

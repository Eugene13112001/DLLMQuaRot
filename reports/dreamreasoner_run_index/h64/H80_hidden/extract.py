import csv,json,hashlib,zipfile,io,gzip,sys,math,statistics
from pathlib import Path
from collections import Counter
p=Path.home()/'Downloads';H=next(p.glob('dream_h64_pilot*'),None)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(f,r):
 with open(f+'.csv','w',newline='') as g:
  w=csv.DictWriter(g,r[0]);w.writeheader();w.writerows(r)

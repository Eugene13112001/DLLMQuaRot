"""Freeze H147 decision labels on the native trajectory and H119 outcomes, before H34-D."""
from pathlib import Path
import pandas as pd,numpy as np,hashlib,os,json,shutil
os.chdir(Path(__file__).parent)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
files={}
def copy(k,name,out):
 d=Path('../h%d_offline'%k)
 f=d/name;h=sha(f)
 assert h+'  '+name in (d/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()
 files[str(f).replace('\\','/')]=h
 shutil.copyfile(f,out)
copy(147,'gates.csv.gz','gates.csv.gz')
copy(147,'traces.csv','traces.csv')
copy(119,'results/traces.csv','outcomes.csv')
copy(147,'paired_endpoints.csv.gz','paired147.csv.gz')
shutil.copyfile('../h147_offline/regression.py','regression.py')
files['../h147_offline/regression.py']=sha(Path('regression.py'))
assert files['../h119_offline/results/traces.csv']=='fc8610691f356ff7b7953e17af346c894f5ae7f837960b02c9653317ff641af4'
Path('inputs.json').write_bytes((json.dumps(files,indent=2)+'\n').encode())
print('Frozen',len(files),'inputs')

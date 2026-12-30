from pathlib import Path
import os,json,shutil,hashlib
os.chdir(Path(__file__).parent)
d=Path('../h149_offline')
hashes={}
for name in ['events.csv','history.csv.gz','regression.py']:
 h=hashlib.sha256((d/name).read_bytes()).hexdigest()
 assert h+'  '+name in (d/'SHA256.txt').read_text().splitlines()
 hashes[name]=h
 shutil.copyfile(d/name,name)
Path('inputs.json').write_bytes((json.dumps(hashes,indent=2)+'\n').encode())

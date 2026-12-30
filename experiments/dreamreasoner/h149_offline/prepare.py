from pathlib import Path
import hashlib,shutil,os,json
os.chdir(Path(__file__).parent)
hashes={}
for name in ['gates.csv.gz','traces.csv','regression.py']:
 d=Path('../h148_offline')
 sha=hashlib.sha256((d/name).read_bytes()).hexdigest()
 assert sha+'  '+name in (d/'SHA256.txt').read_text().splitlines()
 hashes[name]=sha
 shutil.copyfile(d/name,name)
Path('inputs.json').write_bytes((json.dumps(hashes,indent=2)+'\n').encode())
print(hashes)

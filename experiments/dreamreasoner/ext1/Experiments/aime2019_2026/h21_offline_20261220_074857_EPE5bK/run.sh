set -euo pipefail
py=$1
d=$2
"$py" -P -u "$d/h21.py" >"$d/report.txt" 2>&1 || { tail -n 16 "$d/report.txt"; exit 1; }
"$py" -P - "$d" <<'END21'
import zipfile,hashlib,sys,os
from pathlib import Path
d=Path(sys.argv[1])
files=[x for x in sorted(d.iterdir()) if x.is_file() and x.name!='runner.log']
assert all((d/name).stat().st_size>0 for name in ('models.json','policy_scores.csv','length_scores.csv','predictions.csv','features.csv','sources.csv','report.txt'))
manifest=d/'SHA256SUMS'
manifest.write_text(''.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+x.name+'\n' for x in files))
tmp=Path(str(d)+'.zip.part')
z=Path(str(d)+'.zip')
with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as a:
    for x in files+[manifest]:a.write(x,x.name)
with zipfile.ZipFile(tmp) as a:assert a.testzip() is None
os.link(tmp,z);tmp.unlink()
digest=hashlib.sha256(z.read_bytes()).hexdigest()
(d/'FINISHED').write_text('ZIP OK '+str(z)+'\nSHA256 '+digest+'\n')
print((d/'FINISHED').read_text())
END21

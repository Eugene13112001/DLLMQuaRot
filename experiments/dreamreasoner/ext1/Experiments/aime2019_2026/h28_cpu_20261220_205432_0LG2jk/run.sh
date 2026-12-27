set -euo pipefail
d=$1
py=$2
date -u
"$py" -I -u "$d/snapshot/h27.py" | tee "$d/snapshot/report.txt"
"$py" -I -u "$d/h28.py" --raw | tee "$d/report.txt"
"$py" -I - "$d" <<'PY'
import hashlib,sys,zipfile
from pathlib import Path
d=Path(sys.argv[1])
files=[p for p in sorted(d.rglob('*')) if p.is_file() and p.name!='runner.log']
m=d/'SHA256SUMS'
m.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(d))+'\n' for p in files))
z=Path(str(d)+'.zip')
with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as a:
    for p in files+[m]:a.write(p,p.relative_to(d))
with zipfile.ZipFile(z) as a:assert a.testzip() is None
h=hashlib.sha256(z.read_bytes()).hexdigest()
Path(str(z)+'.sha256').write_text(h+'  '+z.name+'\n')
(d/'FINISHED').write_text(h+'\n')
print('ZIP OK',z,h)
PY

set -euo pipefail
py=$1
h=$2
d=$3
nice -n 15 "$py" -I -u "$d/analysis.py" "$h" 2>&1 | tee "$d/report.txt"
"$py" -I - "$d" <<'ZIP65'
from pathlib import Path
import sys,hashlib,zipfile,json,os
d=Path(sys.argv[1]);a=Path(str(d)+'.zip')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[p for p in sorted(d.iterdir()) if p.is_file() and p.name!='runner.log']
s=d/'SHA256.txt';s.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
with zipfile.ZipFile(str(a)+'.part','x',zipfile.ZIP_DEFLATED) as z:
 for p in files+[s]:z.write(p,p.name)
with zipfile.ZipFile(str(a)+'.part') as z:assert z.testzip() is None
os.replace(str(a)+'.part',a)
h=sha(a);Path(str(a)+'.sha256').write_text(h+'  '+a.name+'\n')
status='WITH_ERRORS' if json.loads((d/'errors.json').read_bytes()) else 'FINISHED' if json.loads((d/'verified_meta.json').read_bytes()) else 'EMPTY'
(d/status).write_text(h+'\n')
print(status,'ZIP OK',a,'SHA256',h)
ZIP65

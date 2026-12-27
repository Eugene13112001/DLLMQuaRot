set -euo pipefail
py=$1
d=$2
"$py" -I -u "$d/analysis.py" 2>&1 | tee "$d/report.txt"
"$py" -I - "$d" <<'ZIP61'
from pathlib import Path
import zipfile,hashlib,sys
d=Path(sys.argv[1])
files=[f for f in sorted(d.iterdir()) if f.is_file() and f.name!='runner.log']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
m=d/'SHA256.txt'
m.write_text(''.join(sha(f)+'  '+f.name+'\n' for f in files))
a=d.with_suffix('.zip')
with zipfile.ZipFile(a,'x',zipfile.ZIP_DEFLATED) as z:
 for f in files+[m]:z.write(f,f.name)
with zipfile.ZipFile(a) as z:assert z.testzip() is None
h=sha(a)
Path(str(a)+'.sha256').write_text(h+'  '+a.name+'\n')
(d/'FINISHED').write_text(h+'\n')
print('ZIP OK',a,'SHA256',h)
ZIP61

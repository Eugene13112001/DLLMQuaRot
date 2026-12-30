from pathlib import Path
import hashlib,zipfile
d=Path(__file__).resolve().parent
dl=Path.home()/'Downloads'
out=dl/'H144_Pilot_ext1.pyz'
payload=(dl/'H144_Pilot64.zip').read_bytes()
assert hashlib.sha256(payload).hexdigest()=='e3c9f37d7d75220222636fa3177ddb38a046015a5d64a5d180454d85cdcde173'
with zipfile.ZipFile(out,'w') as z:
    for n in ('__main__.py','worker.py','queue.sh','FORMAT.md'):
        b=((d/n).read_text(encoding='utf-8-sig').rstrip()+'\n').encode()
        z.writestr(zipfile.ZipInfo(n),b)
    z.writestr(zipfile.ZipInfo('H144_Pilot64.zip'),payload)
h=hashlib.sha256(out.read_bytes()).hexdigest()
print(out,out.stat().st_size,h)
out.with_suffix('.pyz.sha256').write_bytes((h+'  '+out.name+'\n').encode())
cmd="""(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || exit 1
cd "$HOME/quantization/DLLMQuaRot"
pkg="$PWD/H144_Pilot_ext1.pyz"
[[ -s "$pkg" ]] || pkg="$HOME/H144_Pilot_ext1.pyz"
[[ -s "$pkg" ]] || { echo "Upload H144_Pilot_ext1.pyz to $PWD"; exit 1; }
echo "HASH  $pkg" | sha256sum -c -
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
df -hP .
"$HOME/venvs/dreamreasoner-tom/bin/python" -I -B -u "$pkg" start
)
"""
(dl/'H144_start_ext1.txt').write_bytes(cmd.replace('HASH',h).encode())

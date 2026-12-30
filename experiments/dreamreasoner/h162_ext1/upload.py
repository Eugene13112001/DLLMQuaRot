"""One SSH session from Windows. Send verified H162 zipapp and start on ext1."""
import base64, hashlib, subprocess, sys
from pathlib import Path
DIGEST='PACKAGE_HASH'
FILE=Path(__file__).resolve().with_name('H162_ext1.pyz')
REMOTE=r"""
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo "Wrong SSH target"; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
pkg="$PWD/H162_ext1.pyz"
tmp=$(mktemp "$PWD/.upload_h162_XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat > "$tmp"
echo "DIGEST  $tmp" | sha256sum -c -
if [[ -e "$pkg" || -L "$pkg" ]]; then
    [[ -f "$pkg" && ! -L "$pkg" ]] || exit 1
    echo "DIGEST  $pkg" | sha256sum -c - || { echo "Existing package differs. Preserved original."; exit 1; }
else
    ln -- "$tmp" "$pkg"
fi
echo "Verified $pkg"
df -hP /data
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
df -hP .
"$py" -I -B -u "$pkg" start
""".replace('DIGEST',DIGEST)
def main():
    data=FILE.read_bytes()
    if hashlib.sha256(data).hexdigest()!=DIGEST:sys.exit('Wrong local SHA256')
    print('Local SHA256 OK. Enter SSH password when prompted. Upload package + start H162.',flush=True)
    remote='bash -c "$(printf %s '+base64.b64encode(REMOTE.encode()).decode()+' | base64 -d)"'
    for port,host in [('30018','10.0.116.11'),('10210','proxy2.cod.phystech.edu')]:
        print('Connecting to',host,port,flush=True)
        rc=subprocess.run(['ssh.exe','-T','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
              '-o','ClearAllForwardings=yes','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=4',
              '-p',port,'evgeniystep@'+host,remote],input=data).returncode
        if rc!=255:break
    sys.exit(rc)
if __name__=='__main__':main()

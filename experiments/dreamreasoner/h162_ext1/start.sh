(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || exit 1
cd "$HOME/quantization/DLLMQuaRot"
pkg="$PWD/H162_ext1.pyz"
[[ -s "$pkg" ]] || pkg="$HOME/H162_ext1.pyz"
[[ -s "$pkg" ]] || { echo "Upload H162_ext1.pyz first"; exit 1; }
echo "PACKAGE_HASH  $pkg" | sha256sum -c -
df -hP /data
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$HOME/venvs/dreamreasoner-tom/bin/python" -I -B -u "$pkg" start
)

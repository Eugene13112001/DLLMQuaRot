(
set -euo pipefail
umask 077
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || { echo "Need evgeniystep@ext1"; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
b="$PWD/out/aime2019_2026"
o="$b/dream_h64_pilot100_4x32_24576_v1"
a="$b/dream_attention_commit_0db22f27bf38"
r="$b/dream_h35_bf_audit_24576_v1"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
locks="$HOME/.cache/dream_aime/gpu_locks"
test -x "$py"
for f in "$r/FINISHED" "$r/h35.zip" "$a/probe.py"; do test -s "$f" || { echo "Missing $f"; exit 1; }; done
[[ $(realpath "$b") == /data/* && ! -L "$o" ]] || exit 1
"$py" -I -c 'import shutil,sys; f=shutil.disk_usage(sys.argv[1]).free; print("Free /data GiB",round(f/2**30,2));sys.exit(75 if f<20*2**30 else 0)' "$b" || { echo "STOP: /data below 20 GiB or unavailable"; exit 1; }
mkdir -p "$o" "$locks" "$o/work"
export TMPDIR="$o/work"
exec 9>>"$o/queue.lock"
flock -n 9 || { echo "H64 already active"; exit 0; }
unset PYTHONHOME PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$b/dream_kvq4_trace_dreamreasoner_aime90_v1/src:$b/dream_star_kvq_paper_v2_9e7d697bfa96/python_deps:$PWD:$b/dream_qumix_decodecal64x512_g128_b32_aime8_v2:$b/dream_qumix_b32_t09_g16384_holdout7_v1"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
df -hP "$o"
put64(){
 local t
 t=$(mktemp "$o/stage_XXXXXX")
 cat > "$t"
 if [[ -e "$o/$1" ]]; then cmp "$t" "$o/$1" || { echo "Version conflict: $1"; exit 1; }; rm -- "$t"; else mv -n "$t" "$o/$1"; fi
}

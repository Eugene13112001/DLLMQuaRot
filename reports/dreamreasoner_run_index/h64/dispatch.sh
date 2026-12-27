set -euo pipefail
py=$1; o=$2; a=$3; r=$4; locks=$5
b=$(dirname "$o")
if [[ ! -s "$o/plan.json" ]]; then
 echo "CPU preparing training corpus"
 prep="$py"
 if ! "$py" -I -c 'import requests,pyarrow.parquet' 2>/dev/null; then
   prep="$o/work/prep/bin/python"
   if [[ ! -x "$prep" ]]; then "$py" -I -m venv "$o/work/prep"; fi
   "$prep" -I -m pip install --no-cache-dir --disable-pip-version-check --only-binary=:all: requests pyarrow
 fi
 "$prep" -I -u "$o/sources.py" "$o/sources"
 "$py" -I -u "$o/split64.py" "$o/sources" "$b" "/tmp/evgeniystep-dream-$(id -u)-v1" "$o"
fi
echo "$(date -Is) H64 CPU validation" 
"$py" -P -u "$o/pilot64.py" "$o" "$a" "$r" check
[[ ! -f "$o/FINISHED" ]] || exit 0
declare -A until_time=()
while [[ ! -f "$o/FINISHED" ]]; do
  while read -r i uuid free mode; do
    [[ "$i" =~ ^[0-6]$ && "$uuid" == GPU-* && "$free" =~ ^[0-9]+$ && "$mode" == Default ]] || continue
    (( free >= 57344 && $(date +%s) >= ${until_time[$i]:-0} )) || continue
    exec 8>>"$locks/$uuid.lock"
    if ! flock -n 8; then exec 8>&-; continue; fi
    sleep 3
    read -r idx mem kind < <(timeout 30s nvidia-smi -i "$uuid" --query-gpu=index,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',') || { exec 8>&-; continue; }
    if [[ "$idx" != "$i" || "$kind" != Default || ! "$mem" =~ ^[0-9]+$ ]] || (( mem<57344 )); then
      exec 8>&-; continue
    fi
    attempt=$(mktemp "$o/attempt_XXXXXX.log")
    echo "$(date -Is) GPU=$idx UUID=$uuid free=$mem log=$attempt"
    rc=0
    CUDA_VISIBLE_DEVICES="$uuid" "$py" -P -u "$o/pilot64.py" "$o" "$a" "$r" run </dev/null >"$attempt" 2>&1 || rc=$?
    exec 8>&-
    tail -n 10 "$attempt"
    if [[ -f "$o/FINISHED" ]]; then echo "COMPLETE $o/index.json"; exit 0; fi
    if (( rc==75 )); then echo 'STOP reserve'; exit 75; fi
    if grep -Eqi 'CUDA out of memory|OutOfMemoryError|devices are busy' "$attempt"; then
      until_time[$i]=$(( $(date +%s)+900 ))
      echo "$(date -Is) resource error, retrying after cooldown"
      break
    fi
    echo "Worker exit=$rc, inspect $attempt"; exit 1
  done < <(timeout 30s nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
  echo "$(date -Is) Waiting for Default GPU 0-6 with 56 GiB"
  sleep 60
done

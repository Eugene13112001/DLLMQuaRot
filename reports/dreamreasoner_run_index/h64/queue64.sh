set -euo pipefail
py=$1; o=$2; a=$3; r=$4; locks=$5
while (( $(df -Pk "$o" | awk 'NR==2 {print $4}') < 5242880 )); do echo "Waiting for 5 GiB disk"; sleep 120; done
echo "$(date -Is) H64 CPU validation" 
"$py" -P -u "$o/h64.py" "$o" "$a" "$r" check
[[ ! -f "$o/FINISHED" ]] || exit 0
declare -A until_time=()
while [[ ! -f "$o/FINISHED" ]]; do
  for root in "$H64_TMP" "$o"; do
    while (( $(df -Pk "$root" | awk 'NR==2 {print $4}') < 8388608 )); do echo "$(date -Is) waiting disk $root"; sleep 120; done
  done
  if (( $(df -Pk "$o" | awk 'NR==2 {print $4}') < 5242880 )); then
    echo "$(date -Is) waiting for 5 GiB disk"
    sleep 120; continue
  fi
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
    CUDA_VISIBLE_DEVICES="$uuid" "$py" -P -u "$o/h64.py" "$o" "$a" "$r" run </dev/null >"$attempt" 2>&1 || rc=$?
    exec 8>&-
    tail -n 10 "$attempt"
    if [[ -f "$o/FINISHED" ]]; then echo "COMPLETE $o/index.json"; exit 0; fi
    if grep -Eqi 'CUDA out of memory|OutOfMemoryError|disk low|No space left on device|devices are busy' "$attempt"; then
      until_time[$i]=$(( $(date +%s)+900 ))
      echo "$(date -Is) resource error, retrying after cooldown"
      break
    fi
    echo "Worker exit=$rc, inspect $attempt"; exit 1
  done < <(timeout 30s nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
  echo "$(date -Is) Waiting for Default GPU 0-6 with 56 GiB"
  sleep 60
done

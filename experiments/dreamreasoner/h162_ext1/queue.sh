set -euo pipefail
py=$1
o=$2
locks=$3
trap 'echo "$(date -Is) H162 queue exit $?"' EXIT
"$py" -B -P -u "$o/worker.py" "$o" prepare
finish() { "$py" -B -P -u "$o/worker.py" "$o" finish; }
if [[ -s "$o/COLLECTED" ]]; then finish; exit 0; fi
declare -A cooldown=()
oom=0
while :; do
 (( $(df -B1 --output=avail "$o" | tail -1) >= 21480079360 )) || exit 75
 while read -r i uuid mem mode name; do
  [[ "$i" =~ ^[3-6]$ && "$name" == *H200* && "$mode" == Default && "$uuid" == GPU-* && "$mem" =~ ^[0-9]+$ ]] || continue
  (( mem>=40960 && SECONDS>=${cooldown[$i]:-0} )) || continue
  exec 8>>"$locks/$uuid.lock"
  if flock -n 8; then
   if ! read -r idx mb kind < <(timeout 30 nvidia-smi -i "$uuid" --query-gpu=index,memory.free,compute_mode --format=csv,noheader,nounits | tr -d ',') || [[ "$idx" != "$i" || "$kind" != Default || ! "$mb" =~ ^[0-9]+$ ]] || ((mb<40960)); then
     exec 8>&-
     continue
   fi
   log=$(mktemp "$o/gpu${i}_XXXXXX.log")
   echo "$(date -Is) H162 GPU=$i UUID=$uuid free=$mb MiB | $log"
   rc=0
   CUDA_VISIBLE_DEVICES="$uuid" "$py" -B -P -u "$o/worker.py" "$o" run >"$log" 2>&1 || rc=$?
   tail -n 16 "$log"
   exec 8>&-
   if (( rc==0 )); then test -s "$o/COLLECTED"; finish; exit 0; fi
   if (( rc==75 )); then exit 75; fi
   if grep -Eiq 'CUDA out of memory|cudaErrorMemoryAllocation|OutOfMemoryError' "$log"; then
    oom=$((oom+1))
    (( oom<=6 )) || { echo "OOM retry limit reached; resume with same command";exit "$rc"; }
    cooldown[$i]=$((SECONDS+300))
    echo "OOM $oom; retry pending jobs only, GPU $i cooldown 300 s"
    continue
   fi
   exit "$rc"
  fi
  exec 8>&-
 done < <(timeout 30 nvidia-smi --query-gpu=index,uuid,memory.free,compute_mode,name --format=csv,noheader,nounits | tr -d ',' | sort -k3,3nr)
 echo "$(date -Is) Waiting for Default H200 GPU 3-6 >=40 GiB"
 sleep 45
done

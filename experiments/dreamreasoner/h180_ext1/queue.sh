#!/usr/bin/env bash
set -euo pipefail
py=$1
o=$2
locks=$3
trap 'echo "$(date -Is) H180 queue exit $?"' EXIT
"$py" -B -P -u "$o/run.py" "$o" prepare
finish() { "$py" -B -P -u "$o/run.py" "$o" finish; }
if [[ -s "$o/COLLECTED" ]]; then finish; exit 0; fi
oom=0
readgpu() {
  local line
  line=$(timeout 30 nvidia-smi -i 7 --query-gpu=index,uuid,memory.free,compute_mode,utilization.gpu,name --format=csv,noheader,nounits | tr -d ',') || return 1
  read -r idx uuid mb mode util name <<<"$line"
  [[ "$idx" == 7 && "$uuid" == GPU-* && "$mode" == Default && "$name" == *H200* && "$mb" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] && ((mb>=40960 && util<=20))
}
while :; do
  (( $(df -B1 --output=avail "$o"|tail -1) >= 21541945344 )) || exit 75
  if readgpu; then
    saved=$uuid
    exec 8>>"$locks/$uuid.lock"
    if flock -n 8; then
      sleep 5
      if readgpu && [[ "$saved" == "$uuid" ]]; then
        log=$(mktemp "$o/gpu7_XXXXXXXX.log")
        echo "$(date -Is) H180 GPU 7 $uuid free=$mb MiB util=$util | $log"
        rc=0
        CUDA_VISIBLE_DEVICES="$uuid" "$py" -B -P -u "$o/run.py" "$o" run >"$log" 2>&1 || rc=$?
        exec 8>&-
        tail -n 15 "$log"
        if ((rc==0)); then finish; exit 0; fi
        if ((rc==75)); then exit 75; fi
        if grep -Eiq 'CUDA out of memory|cudaErrorMemoryAllocation|OutOfMemoryError' "$log" && ((oom<6)); then
          oom=$((oom+1))
          echo "OOM retry $oom/6 in 300s, keep completed contexts"
          sleep 300
          continue
        fi
        exit "$rc"
      fi
    fi
    exec 8>&-
  fi
  echo "$(date -Is) Waiting GPU 7 only, 40 GiB, load <=20%, free MiB=${mb:-unknown} load=${util:-unknown}"
  sleep 45
done

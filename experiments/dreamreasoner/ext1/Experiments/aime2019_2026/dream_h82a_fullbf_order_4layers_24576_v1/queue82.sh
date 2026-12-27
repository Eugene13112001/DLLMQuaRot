#!/usr/bin/env bash
set -euo pipefail

py=$1
o=$2
a=$3
r=$4
h81=$5
locks=$6

echo "$(date -Is) H82-A CPU validation"

"$py" -P -u "$o/h82.py" "$o" "$a" "$r" "$h81" check

echo "$(date -Is) CPU validation passed"

declare -A cooldown=()

while [[ ! -f "$o/FINISHED" ]]; do

    avail=$(df -B1 --output=avail "$o" | tail -1)

    if (( avail < 21474836480 )); then
        echo "STOP: disk below 20 GiB"
        exit 75
    fi

    while read -r i uuid mem mode; do

        [[ "$i" =~ ^[0-6]$ ]] || continue
        [[ "$uuid" == GPU-* ]] || continue
        [[ "$mode" == Default ]] || continue
        [[ "$mem" =~ ^[0-9]+$ ]] || continue

        (( mem >= 57344 )) || continue
        (( $(date +%s) >= ${cooldown[$i]:-0} )) || continue

        exec 8>>"$locks/$uuid.lock"

        if ! flock -n 8; then
            exec 8>&-
            continue
        fi

        sleep 3

        read -r idx free kind < <(
            timeout 30s nvidia-smi -i "$uuid" \
              --query-gpu=index,memory.free,compute_mode \
              --format=csv,noheader,nounits | tr -d ','
        ) || {
            exec 8>&-
            continue
        }

        if [[ "$idx" != "$i" || "$kind" != Default ||
              ! "$free" =~ ^[0-9]+$ ]] || (( free < 57344 )); then
            exec 8>&-
            continue
        fi

        log=$(mktemp "$o/gpu${i}_XXXXXX.log")

        echo "$(date -Is) GPU=$idx UUID=$uuid free=$free MiB"
        echo "Worker log $log"

        rc=0

        CUDA_VISIBLE_DEVICES="$uuid" \
        "$py" -P -u "$o/h82.py" \
          "$o" "$a" "$r" "$h81" run \
          </dev/null >"$log" 2>&1 || rc=$?

        exec 8>&-

        tail -n 20 "$log"

        if [[ -f "$o/FINISHED" ]]; then
            echo "H82-A COMPLETE"
            exit 0
        fi

        if grep -Eqi 'DISK_LOW_20_GIB|No space left on device' "$log"; then
            echo "Disk safety stop. Completed results preserved."
            exit 75
        fi

        if grep -Eqi 'CUDA out of memory|OutOfMemoryError|devices are busy' "$log"; then
            cooldown[$i]=$(( $(date +%s)+1800 ))
            echo "$(date -Is) OOM GPU $i, cooldown 30 min"
            continue
        fi

        echo "Worker failed rc=$rc"
        echo "Inspect $log"
        exit 1

    done < <(
        timeout 30s nvidia-smi \
          --query-gpu=index,uuid,memory.free,compute_mode \
          --format=csv,noheader,nounits |
          tr -d ',' | sort -k3,3nr
    )

    echo "$(date -Is) Waiting for Default GPU 0-6 with 56 GiB"
    sleep 60

done

(
set -euo pipefail
[[ "$(hostname -s)" == ext1 ]]
cd "$HOME/quantization/DLLMQuaRot"
out=out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1
mkdir -p "$out"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
test -x "$py"
for id in {60..89}; do
  test -s "out/aime2024/dreamreasoner8b_b32_bf16_t09_g16384_thinking/item_${id}.json"
done
log="$out/queue_$(date -u +%Y%m%d_%H%M%S).log"
nohup bash -s -- "$py" "$out" >"$log" 2>&1 <<'QUEUE' &
set -euo pipefail
py=$1
out=$2
exec 9>>"$out/run.lock"
exec 8>>"$out/full_queue.lock"
flock -n 8 || { echo 'Полная очередь уже запущена'; exit 0; }
echo 'Ожидаю завершения предыдущего запуска, если он активен'
flock 9
while true; do
  while IFS=, read -r uuid free; do
    uuid=${uuid//[[:space:]]/}
    if (( free >= 40960 )) && CUDA_VISIBLE_DEVICES="$uuid" "$py" -c 'import torch; torch.empty(1, device="cuda"); assert torch.cuda.is_bf16_supported()'; then
      export CUDA_VISIBLE_DEVICES="$uuid"
      echo "$(date -Is) GPU $uuid"
      export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
      exec "$py" -u -m blockkv.dream_qumix_probe
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr)
  echo "$(date -Is) Жду 40 ГиБ"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

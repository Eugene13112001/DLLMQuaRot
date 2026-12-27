set -euo pipefail
py=$1
o=$2
url=https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl
echo "CPU preparation $(date -u)"
old="$o/../dream_h23_lcb30_k4v4_24576_v1"
if [[ ! -s "$o/test6.jsonl" && -s "$old/test6.jsonl" ]]; then
  cp "$old/test6.jsonl" "$o/test6.part"
  "$py" -I -u "$o/select23.py" "$o/test6.part" "$o"
  mv "$o/test6.part" "$o/test6.jsonl"
elif [[ ! -s "$o/test6.jsonl" ]]; then
  curl -fLsS --retry 3 --connect-timeout 20 --max-time 900 "$url" -o "$o/test6.part"
  "$py" -I -u "$o/select23.py" "$o/test6.part" "$o"
  mv "$o/test6.part" "$o/test6.jsonl"
else
  "$py" -I -u "$o/select23.py" "$o/test6.jsonl" "$o"
fi
if timeout 40 docker run --pull=never --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 32 --memory 512m --cpus 1 --user 65534:65534 --runtime runc python:3.11-slim-bookworm python -I -B -c 'print("Docker smoke OK")'; then
  echo 'Container smoke passed. Scoring is a separate step.'
else
  echo 'Docker smoke failed. Scoring requires separate setup.'
fi
"$py" -P -u "$o/pilot.py" prepare
exec "$py" -P -u "$o/pilot.py" manage

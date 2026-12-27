set -euo pipefail
py=$1
o=$2
echo "CPU validation $(date -u)"
"$py" -P -u "$o/pilot.py" prepare
exec "$py" -P -u "$o/pilot.py" manage

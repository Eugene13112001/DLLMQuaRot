(
set -euo pipefail
[[ $(hostname -s) == ext1 && $(id -un) == evgeniystep ]] || exit 1
cd "$HOME/quantization/DLLMQuaRot/out/aime2019_2026"
log=$(mktemp "$PWD/switch_to_rank_XXXXXX.log")
echo "Отчёт: $log"
"$HOME/venvs/dreamreasoner-tom/bin/python" -u - <<'PY' | tee "$log"
import os, signal, time, subprocess
from pathlib import Path
from datetime import datetime,timezone
base=Path.cwd()
py=str(Path.home()/"venvs/dreamreasoner-tom/bin/python")
att=str(base/"dream_attention_commit_0db22f27bf38")
full=base/"dream_aime90_full_order_k4v4_v1"
rank=base/"dream_aime90_bf_rank_k4v4_v1"
def args(pid):
    p=Path("/proc")/str(pid)
    try:
        if p.stat().st_uid==os.getuid():
            return (p/"cmdline").read_bytes().decode().rstrip("\0").split("\0")
    except (OSError,UnicodeError): pass
    return []
def queue(pid,d,name):
    a=args(pid)
    return len(a)==6 and Path(a[0]).name=="bash" and Path(a[1]).parent==base and Path(a[1]).name.startswith("resume_rank_full_") and a[2:]==[py,str(d),att,str(d/name)]
def workers(d,name):
    expected=[py,"-u",str(d/name),str(d),att,"run"]
    return [int(p.name) for p in Path("/proc").glob("[0-9]*") if args(p.name)==expected]
print(datetime.now(timezone.utc))
if not (queue(2998191,rank,"rank.py") or workers(rank,"rank.py")):
    raise SystemExit("Очередь BF-rank не подтверждена. Ничего не остановлено.")
if args(2998187) and not queue(2998187,full,"full.py"):
    raise SystemExit("PID BF-full изменился. Ничего не остановлено.")
def stop(pid,check):
    try:
        fd=os.pidfd_open(pid)
        try:
            if check():
                signal.pidfd_send_signal(fd,signal.SIGTERM)
                print("SIGTERM BF-full",pid)
        finally:os.close(fd)
    except ProcessLookupError: pass
if queue(2998187,full,"full.py"):
    stop(2998187,lambda:queue(2998187,full,"full.py"))
sent=set()
for _ in range(50):
    live=workers(full,"full.py")
    for pid in live:
        if pid not in sent:
            stop(pid,lambda:pid in workers(full,"full.py"))
            sent.add(pid)
    if not live and not queue(2998187,full,"full.py"): break
    time.sleep(2)
else: raise SystemExit("Остановка BF-full пока не подтверждена")
print("BF-full неактивен. Готовых JSON:",len(list(full.glob("[0-9]*_*.json"))))
for _ in range(24):
    active=workers(rank,"rank.py")
    if active:
        print("BF-rank Python PID",active)
        for line in subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True).splitlines():
            uuid,pid,mem=map(str.strip,line.split(","))
            if pid.isdigit() and int(pid) in active:
                idx=subprocess.check_output(["nvidia-smi","-i",uuid,"--query-gpu=index","--format=csv,noheader"],text=True).strip()
                print("BF-rank GPU",idx,"PID",pid,mem,"MiB")
                raise SystemExit(0)
    if not queue(2998191,rank,"rank.py") and not active: break
    time.sleep(5)
print("BF-rank очередь активна:",queue(2998191,rank,"rank.py"),"CUDA пока не подтверждена")
print("\n".join((rank/"queue_resume_UGSAo6.log").read_text(errors="replace").splitlines()[-6:]))
PY
)

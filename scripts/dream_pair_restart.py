"""Linux coordinator for the two paper-reconstruction queues. Invoke via the bundled launcher."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC=Path(__file__).resolve().parent.parent
REPO=Path.cwd()
BASE=REPO/"out/aime2019_2026"
OLD={"star":BASE/"dream_star_sgat32_tac16_b32_t09_v1","kvq":BASE/"dream_dllm_kvq2_b32_t09_g16384_allblocks_v1"}
PY=sys.executable


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def log(message):
    print(stamp(),message,flush=True)


def stop_legacy():
    # Match exact directory arguments or executable paths inside the two old directories.
    mine=os.getuid()
    def match(proc):
        if proc.stat().st_uid!=mine or (proc/"cwd").resolve()!=REPO:
            return False
        args=(proc/"cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
        if Path(args[0]).name not in ("bash","python","python3","python3.11"):
            return False
        for arg in args[1:]:
            if "\n" in arg or not arg.startswith(("/", "out/")):
                continue
            path=(REPO/arg).resolve()
            if any(path==d or d in path.parents for d in OLD.values()):
                return True
        return False
    for _ in range(20):
        hits=[]
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                if match(proc):
                    hits.append(int(proc.name))
            except (OSError,RuntimeError):
                continue
        if not hits:
            return
        for pid in hits:
            try:
                fd=os.pidfd_open(pid)
                try:
                    if match(Path(f"/proc/{pid}")):
                        signal.pidfd_send_signal(fd,signal.SIGTERM)
                        log(f"Stopping old STaR/KVQ process {pid}")
                finally:
                    os.close(fd)
            except ProcessLookupError:
                pass
        time.sleep(2)
    raise RuntimeError("Legacy workers still running")


def acquire(method,root,phase,env):
    need=110 if method=="star" else 64
    locks=Path.home()/".cache/dream_aime/gpu_locks"
    locks.mkdir(parents=True,exist_ok=True)
    while True:
        rows=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True)
        cards=[(int(free),uuid.strip()) for uuid,free in (line.split(",") for line in rows.splitlines())]
        for free,uuid in sorted(cards,reverse=True):
            if free<need*1024:
                continue
            with (locks/(uuid+".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                cuda=dict(env,CUDA_VISIBLE_DEVICES=uuid)
                check=subprocess.run([PY,"-c","import torch,sys; torch.empty(1,device='cuda'); sys.exit(not torch.cuda.is_bf16_supported())"],env=cuda,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                if check.returncode:
                    continue
                cmd=([PY,"-u",str(SRC/"scripts/dream_star_aime.py"),str(root),"--dense-paper"] if method=="star"
                     else [PY,"-u","-m","blockkv.dream_dllm_kvq_archive",str(root),"--paper"])
                if phase=="pilot":
                    cmd.append("--pilot-only")
                path=root/f"{phase}_{stamp()}.log"
                log(f"{method} {phase} {uuid} {path}")
                with path.open("w") as stream:
                    rc=subprocess.call(cmd,env=cuda,stdout=stream,stderr=subprocess.STDOUT)
                if rc:
                    raise RuntimeError(f"{method} {phase} returned {rc}; see {path}")
                return
        log(f"{method} waiting for accessible GPU with {need} GiB")
        time.sleep(60)


def main(root):
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(filter(None,(str(SRC),os.getenv("PYTHONPATH")))),PYTHONUNBUFFERED="1")
    # -m resolves cwd before PYTHONPATH; use safe-path mode to force the bundled modules.
    env["PYTHONSAFEPATH"]="1"
    datasets=Path.home()/".cache/dream_aime"
    private=dict(env,HF_HUB_CACHE=str(datasets/"dataset_hub"),HF_DATASETS_CACHE=str(datasets/"datasets"),
                 HF_HUB_OFFLINE="0",HF_DATASETS_OFFLINE="0",HUGGINGFACE_HUB_CACHE=str(datasets/"dataset_hub"))
    import torch, transformers, datasets as hf_datasets, scipy
    from transformers import AutoConfig, AutoTokenizer
    from blockkv.dream_tom import MODEL,REV
    from blockkv.dream_star_dense import fit
    from blockkv.dream_kvq_trace_full import distances
    opts=dict(revision=REV,local_files_only=True,trust_remote_code=True)
    cfg=AutoConfig.from_pretrained(MODEL,**opts)
    AutoTokenizer.from_pretrained(MODEL,**opts)
    import scripts.dream_star_aime as driver
    manifest=next(p for p in (driver.HOLD/"manifest.json",driver.ARCH/"manifest.json") if p.is_file())
    rows=[r for r in driver.read(manifest)["rows"] if 2019<=r["year"]<=2026]
    if len({r["id"] for r in rows})!=240 or any(sum(r["year"]==y for r in rows)!=30 for y in range(2019,2027)):
        raise ValueError("Invalid AIME manifest")
    driver.read(driver.PILOT/"item_60.json")
    for i in range(60,90):
        driver.read(driver.OLD/"dreamreasoner8b_b32_qumix_t09_g16384_full_v1"/f"item_{i}.json")
    methods=("kvq","star")
    for method in methods:
        dest=root/method
        dest.mkdir(exist_ok=True)
        subprocess.run([PY,"-m","blockkv.dream_calibration_data_v2",method,str(dest)],env=private,check=True)
    # Six projections take hidden_size inputs, down_proj takes intermediate_size.
    basis_bytes=4*cfg.num_hidden_layers*(6*cfg.hidden_size**2+cfg.intermediate_size**2)
    written=sum(p.stat().st_size for p in (root/"star").glob("[0-9]*.pt"))
    free=shutil.disk_usage(root).free
    log(f"Dense SGAT basis storage {basis_bytes/2**30:.1f} GiB; free {free/2**30:.1f} GiB")
    if free < max(0,basis_bytes-written):
        raise RuntimeError("Insufficient space for the remaining dense FP32 bases")
    meta=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
              scipy=scipy.__version__,datasets=hf_datasets.__version__,model_revision=REV,
              manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (root/"environment.json").write_text(json.dumps(meta,indent=2))
    stop_legacy()
    for phase in ("pilot","full"):
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs={pool.submit(acquire,m,root/m,phase,env):m for m in methods}
            for job in concurrent.futures.as_completed(jobs):
                job.result()
                log(f"{jobs[job]} {phase} finished")
        if phase=="pilot":
            for dest in [root/"star/item_60.json",root/"kvq/bf16_60.json",root/"kvq/kvq_60.json"]:
                if not json.loads(dest.read_text()):
                    raise ValueError(f"Missing pilot {dest}")
            log("Both pilots passed. Starting full runs.")
    log("Both queues completed")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())


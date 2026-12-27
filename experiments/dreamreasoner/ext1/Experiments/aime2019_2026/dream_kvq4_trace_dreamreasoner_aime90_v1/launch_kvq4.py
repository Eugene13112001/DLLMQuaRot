import runpy, sys
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/"src"), str(root.parent/"dream_star_kvq_paper_v2_9e7d697bfa96"/"python_deps")]
import blockkv
if Path(blockkv.__file__).resolve().parent != root/"src/blockkv":
    raise RuntimeError(f"Unexpected blockkv: {blockkv.__file__}")
runpy.run_module("blockkv.dream_dllm_kvq_archive", run_name="__main__", alter_sys=True)

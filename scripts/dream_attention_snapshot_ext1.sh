(
  set -euo pipefail
  [[ $(hostname -s) == ext1 ]] || { echo 'Нужен ext1'; exit 1; }
  cd "$HOME/quantization/DLLMQuaRot/out/aime2019_2026"
  out=$(mktemp -d "$PWD/attention_snapshot_$(date -u +%Y%m%d_%H%M%S)_XXXX")
  python3 - "$out" <<'PY' | tee "$out/report.txt"
import csv
import gzip
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
runs = {"BF16": "dream_attention_commit_native_bf16_v1", "K4/V4": "dream_attention_commit_0db22f27bf38"}
snap = {arm: sorted(Path(d).glob("[0-9]*_*.json.gz")) for arm, d in runs.items()}
with (out/"per_file.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["trajectory","id","method","source","correct","positions","early_quant_positions","early_bf_positions","hold_tests","candidate_changes","branch_correct"])
    for arm, paths in snap.items():
        print(f"\n{arm}: {len(paths)} файлов")
        for path in paths:
            with gzip.open(path, "rt", encoding="utf8") as f:
                obj=json.load(f)
            c, rows=obj["case"], obj["states"]
            early_q, early_b=set(),set()
            for r in rows:
                p=r["p"]
                if r["bf_candidates"][p]!=r["q_candidates"][p]: continue
                q,b=p in r["q_take"],p in r["bf_take"]
                if q and not b: early_q.add(r["query_gen0"])
                if b and not q: early_b.add(r["query_gen0"])
            tests=[r for r in rows if "held_top" in r]
            key="bf_candidates" if arm=="BF16" else "q_candidates"
            changes=sum(r["held_top"]!=r[key][r["p"]] for r in tests)
            branch=obj.get("intervention")
            result=branch["correct"] if branch is not None else None
            control=obj["control"]["correct"]
            writer.writerow([arm,c["id"],c["mode"],path.resolve(),control,len(c["query_offsets"]),len(early_q),len(early_b),len(tests),changes,result])
            print(f"{c['id']} {c['mode']} | верно {int(control)} | раньше K4/V4 {len(early_q)}, BF16 {len(early_b)} | задержек {len(tests)}, смен кандидата {changes} | итог ветки {result}")
            if arm!="BF16" or c["id"]!=2050: continue
            order={}
            for start, step, positions in obj["control"]["commit_order"]:
                for pos in positions:
                    order[start+pos]=(start,step)
            target=order[1043]
            print("Первое 178: позиция 1043, (начало блока, проход)",target)
            for value, pos in [("94",1029),("49",1032),("22",1035),("13",1038)]:
                times=[order[j] for j in (pos,pos+1)]
                print(value, times, ["до" if t<target else "одновременно" if t==target else "после" for t in times])
print("\nФайлы отчёта:",out)
PY
)

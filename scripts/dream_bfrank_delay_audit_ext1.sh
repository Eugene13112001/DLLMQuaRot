(
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Нужен ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot/out/aime2019_2026"
run="$PWD/dream_aime90_bf_rank_k4v4_v1"
out=$(mktemp -d "$PWD/bfrank_delay_audit_$(date -u +%Y%m%d_%H%M%S)_XXXX")
echo "Каталог снимка: $out"
cp "$run/per_id.csv" "$out/source_per_id.csv"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 "$HOME/venvs/dreamreasoner-tom/bin/python" - "$out" <<'PY' | tee "$out/report.txt"
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

out = Path(sys.argv[1])
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Dream-org/DreamReasoner-8B", revision="ed62b1d2c82ccd234b05ed2463b4c0ee640f2068", local_files_only=True, trust_remote_code=True)
except (ImportError, OSError, ValueError):
    tok = None
    print("Токенизатор недоступен. Контекст по позициям будет записан как token IDs.")

def decode(ids):
    return tok.decode(ids, skip_special_tokens=False) if tok else str(ids)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def gap(q, a):
    return next((i for i,(x,y) in enumerate(zip(q,a)) if x != y), min(len(q),len(a)))

def ending(obj):
    text = obj["text"]
    return dict(pred=obj["pred"], length=obj["length"], cap=int(obj["length"]==16384),
                closed_think=int("</think>" in text), boxed=int("\\boxed" in text), tail=text[-900:])

rows = list(csv.DictReader((out/"source_per_id.csv").open()))
groups = defaultdict(list)
with (out/"per_id.csv").open("w", newline="", encoding="utf-8") as sf, gzip.open(out/"delayed_positions.jsonl.gz","wt",encoding="utf-8") as events, (out/"cases.jsonl").open("w",encoding="utf-8") as cases:
    summary = None
    for row in rows:
        ident, mode = int(row["id"]), row["mode"]
        if ident == 62:
            continue
        ctrl, rank = (read(row[k+"_file"]) for k in ("control","bf_rank"))
        assert ctrl["id"] == rank["id"] == ident and ctrl["mode"] == rank["mode"] == mode
        old, new = bool(ctrl["correct"]), bool(rank["correct"])
        baseline = int(row["bf_correct"])
        outcome = ("сохранён верный" if new else "испорчен") if old else ("исправлен" if new else "остался неверным")
        key = (mode,baseline,old,outcome)
        ids = rank["token_ids"]
        first = None
        pending = {}
        counts = Counter()
        block = None
        previous = {}
        def finish(event, committed):
            event["committed"] = committed
            counts["resolved" if committed else "unresolved"] += 1
            if committed:
                counts["changed_token"] += int(event["history"][0][1] != event["history"][-1][1])
            events.write(json.dumps(event,ensure_ascii=False)+"\n")
        with gzip.open(rank["trace_file"],"rt",encoding="utf-8") as stream:
            for line in stream:
                start,step,q,_,chosen,hidden,qt,qp,bt,bp = json.loads(line)
                if start != block:
                    for event in pending.values():
                        finish(event,False)
                    pending,previous,block = {},{},start
                native, actual = set(q),set(chosen)
                assert len(native)==len(actual)
                delayed = native-actual
                if delayed:
                    counts["changed_passes"] += 1
                    if first is None:
                        first = dict(block_start=start,step=step,delayed=sorted(delayed),advanced=sorted(actual-native))
                for j,t,p,b,v in zip(hidden,qt,qp,bt,bp):
                    pos = start+j
                    if not 0 <= pos < len(ids):
                        continue
                    if j in delayed and j not in pending:
                        pending[j] = dict(id=ident,mode=mode,position=pos,block_start=start,
                                          previous_q=previous.get(j),initial_bf_token=b,initial_bf_p=v,
                                          initial_q_rank=1+sum(x>p for x in qp),initial_bf_rank=1+sum(x>v for x in bp),
                                          history=[])
                    if j in pending:
                        event=pending[j]
                        event["history"].append([step,t,p])
                        if j in actual:
                            assert t==ids[pos]
                            finish(pending.pop(j),True)
                    previous[j]=[step,t,p]
        for event in pending.values():
            finish(event,False)
        assert counts["changed_passes"]==rank["stats"]["changed"]
        offset=gap(ctrl["token_ids"],ids)
        stat=dict(id=ident,mode=mode,bf_correct=baseline,control_correct=int(old),rank_correct=int(new),
                  outcome=outcome,control_pred=ctrl["pred"],rank_pred=rank["pred"],
                  control_length=ctrl["length"],rank_length=rank["length"],
                  first_text_difference=offset if ctrl["token_ids"]!=ids else "",
                  changed_passes=counts["changed_passes"],delayed_committed=counts["resolved"],
                  changed_token=counts["changed_token"],unresolved=counts["unresolved"],
                  control_file=row["control_file"],rank_file=row["bf_rank_file"],trace_file=rank["trace_file"])
        if summary is None:
            summary=csv.DictWriter(sf,fieldnames=stat)
            summary.writeheader()
        summary.writerow(stat)
        groups[key].append(stat)
        if not (old and new):
            examples = {arm:decode(obj["token_ids"][max(0,offset-35):offset+70]) for arm,obj in (("control",ctrl),("rank",rank))}
            cases.write(json.dumps(dict(**stat,first_rank_change=first,context=examples,control=ending(ctrl),rank=ending(rank)),ensure_ascii=False)+"\n")

print("Пилот 62 исключён. Доля пересмотров рассчитана по впервые отложенным позициям до их фиксации.")
for (mode,bf,old,result), group in sorted(groups.items()):
    revised=sum(r["changed_token"] for r in group)
    delayed=sum(r["delayed_committed"] for r in group)
    fractions=[100*r["changed_token"]/r["delayed_committed"] for r in group if r["delayed_committed"]]
    typical=f"{median(fractions):.1f}%" if fractions else "—"
    print(f"{mode} | BF16={bf} control={int(old)} | {result} | задач {len(group)} | смена токена {revised}/{delayed} | медиана по задачам {typical}")
print("Файлы:",out)
PY
)

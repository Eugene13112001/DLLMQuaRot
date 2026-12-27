(
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Нужен ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot/out/aime2019_2026"
src="$PWD/dream_aime90_forced_digit_order_v1"
test -s "$src/per_id.csv"
out=$(mktemp -d "$PWD/bf_first_sensitive_$(date -u +%Y%m%d_%H%M%S)_XXXX")
echo "Отчёт: $out"
cat >"$out/analyze.py" <<'PY'
import csv, gzip, json, random, sys
from pathlib import Path
from statistics import median
from bisect import bisect_left, bisect_right

src,out=map(Path,sys.argv[1:])
att=src.parent/"dream_attention_commit_0db22f27bf38"
snapshot=(src/"per_id.csv").read_bytes()
(out/"source_per_id.csv").write_bytes(snapshot)
records=list(csv.DictReader(snapshot.decode("utf-8-sig").splitlines()))
assert len({(r["mode"],r["id"]) for r in records})==len(records)
rng=random.Random(20261209)

def save(name,rows):
    if not rows:
        return
    with (out/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def earlier(i,mode,e,fingerprint):
    history=src/"history_v1"/f"{i}_{mode}.json"
    data=json.loads(history.read_bytes())
    assert data["fingerprint"]==fingerprint and data["event"]==e,history
    steps=data["steps"]
    assert len(steps)==e["step"]+1 and steps[-1]["top_id"]==e["q_ids"][e["a"]]
    for t in steps:
        trace.append(dict(id=i,mode=mode,history_file=str(history),**{k:t[k] for k in ("step1","top_id","top","confidence","p_event_token","entropy_nats")}))
    return dict(history_file=str(history),entropy=steps[-1]["entropy_nats"],hidden=len(e["positions"]),
                gap_ab_pp=100*(e["q_conf"][e["a"]]-e["q_conf"][e["b"]]),**data["features"])

trace=[]
def features(e,r):
    a=e["a"]
    hidden={j-e["origin"] for j in e["positions"]}
    q=e["q_conf"]
    assert a in hidden and len(hidden)>=2
    margin=q[a]-max(q[j] for j in hidden if j!=a)
    assert margin>0 and q[a]<.9
    near={j for j in range(len(q)) if 0<abs(j-a)<=2 and j+e["origin"]>=0}
    digits=r["history"][0]["p_digits"]
    assert r["history"][0]["step1"]==e["step"]+1
    assert r["history"][0]["fixed"] and r["history"][0]["top_id"]==e["q_ids"][a]
    return dict(margin_pp=100*margin,confidence_pct=100*q[a],
                local_mask_pct=100*len(near&hidden)/len(near) if near else None,
                block_mask_pct=100*len(hidden)/len(q),step=e["step"]+1,
                other_digit_mass_pct=100*(sum(digits)-digits[int(e["q_digit"])]),
                new_top=None,top_conf_jump_pp=None,history_file="",streak=None,
                event_token_jump_pp=None,entropy_delta_nats=None)

rows=[]
for rec in records:
    i,mode=int(rec["id"]),rec["mode"]
    if rec["event"]!="1":
        continue
    base=src/f"{i}_{mode}_control.json"
    c=json.loads(base.read_bytes())
    e=c["event"]
    feat=features(e,c)
    feat.update(earlier(i,mode,e,c["fingerprint"]))
    for arm in ("bf_first","other_first"):
        if not rec[arm+"_correct"].strip():
            continue
        path=src/f"{i}_{mode}_{arm}.json"
        alt=json.loads(path.read_bytes())
        assert alt["event"]==e and alt["fingerprint"]==c["fingerprint"]
        end=alt["history"][-1]
        assert end["fixed"]
        rows.append(dict(id=i,mode=mode,arm=arm,pilot=int(i==62),
            position=e["origin"]+e["a"],initial=e["q_digit"],final=end["top"],
            changed=int(end["top_id"]!=e["q_ids"][e["a"]]),
            before=int(c["correct"]),after=int(alt["correct"]),bf16=int(rec["bf_correct"].lower() in ("true","1")),
            answer_before=c["pred"],answer_after=alt["pred"],**feat,
            control_file=str(base),alternative_file=str(path)))
save("per_event.csv",rows)
save("timeline.csv",trace)
print("Снимок",len(records),"/180. ID 62 исключён. Анализ BF-first.")
main=[r for r in rows if r["arm"]=="bf_first" and not r["pilot"]]
others={(r["id"],r["mode"]):r for r in rows if r["arm"]=="other_first"}
stats=[]
def fmt(x):
    return "—" if x is None else f"{x:.3f}"
def show(label,g):
    if not g:return
    yes=[r for r in g if r["changed"]]
    no=[r for r in g if not r["changed"]]
    print(f"\n{label} | смена {len(yes)}/{len(g)}, устойчивых {len(no)}, уникальных ID {len(set(r['id'] for r in g))}")
    for r in yes:
        o=others.get((r["id"],r["mode"]))
        print(r["id"],r["mode"],repr(r["initial"]),"→",repr(r["final"]),"| ответ",r["answer_before"],"→",r["answer_after"],
              "| верно",r["before"],"→",r["after"],"| other-first",repr(o["final"]) if o else "—",
              "| шаг",r["step"],"серия",r["streak"],"ΔP цифры",fmt(r["event_token_jump_pp"]),"энтропия",fmt(r["entropy"]))
    print("Признак                       Смена   Стабильно    n1/n0  (медианы, для new_top — доли)")
    for k in ("new_top","streak","event_token_jump_pp","top_conf_jump_pp","entropy","entropy_delta_nats","gap_ab_pp","margin_pp","confidence_pct","other_digit_mass_pct","hidden","local_mask_pct","step"):
        x,y=([r[k] for r in group if r[k] is not None] for group in (yes,no))
        def val(v):return (sum(v)/len(v) if k=="new_top" else median(v)) if v else None
        a,b=val(x),val(y)
        print(f"{k:26s} {fmt(a):>9} {fmt(b):>10}   {len(x)}/{len(y)}")
        stats.append(dict(group=label,feature=k,changed_n=len(x),stable_n=len(y),changed=a,stable=b))
    losses=[r for r in g if r["bf16"] and not r["before"]]
    print("Восстановлено потерь BF16",sum(r["after"] for r in losses),"/",len(losses),"| испорчено",sum(r["before"] and not r["after"] for r in g))
first=[r for r in main if 60<=r["id"]<=73]
assert len(first)==26 and {(r["id"],r["mode"]) for r in first if r["changed"]}=={(61,"qumix_k4v4"),(63,"qumix_k4v4"),(64,"dllm_kvq_k4v4")},"Снимок не соответствует исходным 3/23"
show("Исходные 3 против 23",first)
show("Новые с ID 74",[r for r in main if r["id"]>=74])
for m in sorted(set(r["mode"] for r in main)):show(m+" все",[r for r in main if r["mode"]==m])
save("feature_stats.csv",stats)
print("Один ID может встречаться дважды. Пропуски на первом проходе исключены по признаку. Описательная статистика.")
print(out)
PY
python3 "$out/analyze.py" "$src" "$out" | tee "$out/report.txt"
)

(
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Нужен ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot/out/aime2019_2026"
src="$PWD/dream_aime90_forced_digit_order_v1"
test -s "$src/per_id.csv"
out=$(mktemp -d "$PWD/digit_risk_$(date -u +%Y%m%d_%H%M%S)_XXXX")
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
    if history.exists():
        data=json.loads(history.read_bytes())
        assert data["fingerprint"]==fingerprint and data["event"]==e,history
        assert len(data["steps"])==e["step"]+1
        return dict(history_file=str(history),**data["features"])
    pos=e["origin"]+e["a"]
    path=att/f"{i}_{mode}.json.gz"
    if not path.exists() or not e["step"]:
        return {}
    with gzip.open(path,"rt") as f:
        states=json.load(f)["states"]
    rows={r["step1"]:r for r in states if r["start_abs0"]==e["start"]
          and r["query_gen0"]==pos and r["p"]==e["a"]}
    step=e["step"]+1
    cur=rows.get(step)
    if not cur or step-1 not in rows:
        return {}
    a=e["a"]
    if (cur["visible"]!=e["state"] or cur["q_candidates"][a]!=e["q_ids"][a]
        or cur["q_take"]!=[a] or abs(cur["q_p"]-e["q_conf"][a])>1e-5):
        return {}
    prev=rows[step-1]
    same=prev["q_candidates"][a]==e["q_ids"][a]
    return dict(history_file=str(path),new_top=int(not same),
                top_conf_jump_pp=100*(cur["q_p"]-prev["q_p"]))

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
            before=int(c["correct"]),after=int(alt["correct"]),bf16=int(rec["bf_correct"]),
            answer_before=c["pred"],answer_after=alt["pred"],**feat,
            control_file=str(base),alternative_file=str(path)))
save("per_event.csv",rows)
print(f"Снимок {len(records)}/180. Пилот 62 исключён. Один случай на ID в каждой группе.")
print("AUC > 0.5 поддерживает указанное направление. ДИ — 5000 стратифицированных перевыборок ID.")
print("Скачок уверенности сравнивает максимумы двух шагов, их токены могут различаться.")
directions=dict(margin_pp=-1,confidence_pct=-1,local_mask_pct=1,block_mask_pct=1,
                step=-1,other_digit_mass_pct=1,new_top=1,top_conf_jump_pp=1,
                streak=-1,event_token_jump_pp=1,entropy_delta_nats=-1)

def auc(x,y):
    y=sorted(y)
    return sum(bisect_left(y,v)+bisect_right(y,v) for v in x)/(2*len(x)*len(y))

stats=[]
for mode in sorted({r["mode"] for r in records}):
    for arm in ("bf_first","other_first"):
        g=[r for r in rows if not r["pilot"] and r["mode"]==mode and r["arm"]==arm]
        print(f"\n{mode} {arm} | N={len(g)} | история {sum(r['new_top'] is not None for r in g)}")
        for b,a in [(0,1),(1,0),(0,0),(1,1)]:
            ids=[r["id"] for r in g if (r["before"],r["after"])==(b,a)]
            print(f"{b} → {a}: {len(ids)} | ID {ids}")
        for label,subset,positive in [
            ("Смена токена",g,lambda r:r["changed"]),
            ("Исправление среди неверных",[r for r in g if not r["before"]],lambda r:r["after"]),
            ("Ухудшение среди верных",[r for r in g if r["before"]],lambda r:not r["after"]),
            ("Восстановление потери BF16",[r for r in g if r["bf16"] and not r["before"]],lambda r:r["after"])]:
            print(label, sum(positive(r) for r in subset),"/",len(subset))
            for key,sign in directions.items():
                x=[r[key] for r in subset if r[key] is not None and positive(r)]
                y=[r[key] for r in subset if r[key] is not None and not positive(r)]
                if not x or not y:
                    continue
                mx,my=median(x),median(y)
                x,y=[sign*v for v in x],[sign*v for v in y]
                score=auc(x,y)
                lo=hi=None
                if min(len(x),len(y))>=5:
                    draws=sorted(auc(rng.choices(x,k=len(x)),rng.choices(y,k=len(y))) for _ in range(5000))
                    lo,hi=draws[125],draws[4874]
                ci=f"[{lo:.2f}, {hi:.2f}]" if lo is not None else "мало наблюдений"
                print(f"  {key} {'↓' if sign<0 else '↑'} | n={len(x)}/{len(y)} | медианы {mx:.2f}/{my:.2f} | AUC {score:.2f} {ci}")
                stats.append(dict(mode=mode,arm=arm,label=label,feature=key,direction=sign,
                    positive_n=len(x),negative_n=len(y),positive_median=mx,negative_median=my,
                    auc=score,lo95=lo,hi95=hi))
save("feature_stats.csv",stats)
print("Итоги разведочные. Сравнения без поправки за множественность. Пропущенные признаки исключены по отдельности.")
print(out)
PY
python3 "$out/analyze.py" "$src" "$out" | tee "$out/report.txt"
)

import csv
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
SRC = BASE / "dream_qumix_decodecal64x512_g128_b32_aime8_v2"
DEPS = BASE / "dream_star_kvq_paper_v2_9e7d697bfa96/python_deps"
OLD, NEW = 16384, 24576
IDS = [*range(60, 90), *range(2005, 2065)]
EXPECTED = {"bf16": 15, "qm4": 22, "qm2": 28, "kv4": 18, "kv2": 13}

def read(p):
    return json.loads(p.read_bytes())

def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(p)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def folder(m):
    if m.startswith("qm"):
        b = m[-1]
        return BASE / f"dream_qumix_k{b}v{b}_decodecal_240_v1"
    b = 4 if m == "bf16" else m[-1]
    return BASE / f"dream_kvq{b}_trace_dreamreasoner_aime90_v1"

def path(m, i):
    arm = "qumix" if m.startswith("qm") else ("bf16" if m == "bf16" else "kvq")
    return folder(m) / f"{arm}_{i}.json"

def dest(m, i):
    return OUT / m / f"item_{i}.json"

def values(m, r):
    if m.startswith("qm"):
        return r["qumix_tokens"], r["qumix_nfe"], 0, int(r["qumix_correct"])
    return r["gen_tokens"], r["nfe"], (r["scoring_calls"] if m != "bf16" else 0), int(r["correct"])

def selected(m, r):
    n = values(m, r)[0]
    assert n == len(r["token_ids"]) and 0 < n <= OLD
    if n < OLD and not r["eos"]:
        raise ValueError(f"{m}: обнаружена другая причина остановки до 16K")
    return n == OLD and not r["eos"]

def loop(text):
    n = len(text)
    for p in range(1, min(512, n//3) + 1):
        span = max(128, 3*p)
        if span <= n and text[n-span+p:] == text[n-span:n-p]:
            return 1
    return 0

def check():
    for m, target in EXPECTED.items():
        ids = []
        for i in IDS:
            r = read(path(m, i))
            if selected(m, r):
                ids.append(i)
            if m == "bf16":
                r2 = read(folder("kv2") / f"bf16_{i}.json")
                for k in ("token_ids", "correct", "pred", "nfe", "eos"):
                    assert r[k] == r2[k], (i, k)
        assert len(ids) == target, (m, len(ids), target)
        print(f"{m}: {len(ids)} | ID {ids}", flush=True)

def setup(m):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = folder(m)
    sys.path[:0] = [str(d/"src"), str(DEPS), str(SRC), str(Path.cwd())]
    if m.startswith("qm"):
        import dream_qumix_decodecal_aime as old
        sample = read(path(m, 60))
        bits = int(m[-1])
        assert sample["config"]["key_budget"] == sample["config"]["value_bits"] == bits
        files = list(d.glob("quant_runner*.py"))
        matching = [p for p in files if f"bits={bits}" in p.read_text().replace(" ", "")]
        if not matching and bits == 2:
            matching = [p for p in files if "qm.quantize_values(segment_v.float())" in p.read_text().replace(" ", "")]
        impl, = matching
        spec = importlib.util.spec_from_file_location("extend_qumix", impl)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.Observer.inspect = lambda *args: None
        digest = sample["calibration_sha256"]
        cal = next(p for p in d.glob("calibration*.pt") if sha(p) == digest)
        obj = torch.load(cal, weights_only=True, map_location="cpu")
        params = [tuple(t.cuda() for t in layer) for layer in obj["params"]]
        name, rev = old.probe.MODEL, old.probe.REV
    else:
        from blockkv import dream_dllm_kvq_aime as mod
        from blockkv.dream_tom import MODEL as name, REV as rev
        assert Path(mod.__file__).resolve().parent == d/"src/blockkv"
        digest = sha(d/"policy.json")
        policy = read(d/"policy.json")["policy"]
    opts = dict(revision=rev, local_files_only=True, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(name, **opts)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **opts).cuda().eval()
    native = model.block_diffusion_generate
    def longer(*a, **kw):
        assert kw["max_new_tokens"] == OLD and kw["block_length"] == 32
        assert kw["temperature"] == 0 and kw["confidence_threshold"] == .9
        kw["max_new_tokens"] = NEW
        return native(*a, **kw)
    model.block_diffusion_generate = longer

    @torch.inference_mode()
    def generate(i, r):
        bf = read(path("bf16", i))
        meta = bf["meta"]
        prompt, gold, after = meta["prompt"], meta["gold"], meta["after_think"]
        if m.startswith("qm"):
            assert r["calibration_sha256"] == digest and r["revision"] == rev
            assert hashlib.sha256(prompt.encode()).hexdigest() == r["prompt_sha256"]
            assert r["accepted_answers"] == gold and r["after_think"] == after
            assert (r["bf16_nfe"], r["bf16_tokens"], r["bf16_pred"]) == (bf["nfe"], bf["gen_tokens"], bf["pred"])
            baseline = dict(id=i, prompt=prompt, gold=gold[0], pred=bf["pred"],
                            tokens=bf["gen_tokens"], nfe=bf["nfe"])
            q = mod.generate(model, tok, params, baseline, after, digest)
            pred, nfe, scoring = q["qumix_pred"], q["qumix_nfe"], 0
        else:
            assert r["meta"]["policy_hash"] == digest
            assert r["meta"]["prompt"] == prompt and r["meta"]["gold"] == gold
            arm = "archive_bf16" if m == "bf16" else "archive_kvq"
            q = mod.run_item(model, tok, policy, {"prompt": prompt}, arm)
            pred = mod.answer(q["text"], after)
            nfe, scoring = q["nfe"], q["scoring_calls"] if m != "bf16" else 0
        tokens = q["token_ids"]
        assert len(tokens) <= NEW and (q["eos"] or len(tokens) == NEW)
        a = r["token_ids"]
        first = next((j+1 for j,(x,y) in enumerate(zip(a,tokens)) if x != y), None)
        if first is None and len(tokens) < OLD:
            first = len(tokens)+1
        return dict(id=i, mode=m, max_new_tokens=NEW, policy_hash=digest,
                    token_ids=tokens, text=q["text"], pred=pred, correct=int(pred in gold),
                    eos=q["eos"], nfe=nfe, scoring=scoring,
                    first_difference_1based=first, prefix_ok=first is None)
    return generate

def run(m):
    (OUT/m).mkdir(exist_ok=True)
    generate = None
    for i in IDS:
        src = path(m, i)
        r = read(src)
        if not selected(m, r):
            continue
        p = dest(m, i)
        fingerprint = sha(src)
        if p.exists():
            q = read(p)
            assert (q["source_sha256"],q["max_new_tokens"],q["mode"],q["id"]) == (fingerprint,NEW,m,i)
            continue
        if generate is None:
            generate = setup(m)
        print("Starting", m, i, flush=True)
        q = generate(i, r)
        q["source_sha256"] = fingerprint
        save(p, q)
        print(m, i, "tokens", len(q["token_ids"]), "correct", q["correct"],
              "prefix_ok", q["prefix_ok"], "first_difference", q["first_difference_1based"], flush=True)

def csvfile(name, rows):
    p = OUT/name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)

def report():
    rows, summary = [], []
    for m in EXPECTED:
        for i in IDS:
            r = read(path(m,i))
            n, fe, sc, ok = values(m,r)
            ext = selected(m,r)
            q = read(dest(m,i)) if ext else None
            if ext:
                assert q["source_sha256"] == sha(path(m,i))
            rows.append(dict(mode=m,id=i,year=2024 if i<100 else (2025 if i<2035 else 2026),
                rerun=int(ext),prefix_ok=int(q["prefix_ok"]) if ext else "",
                first_difference=q["first_difference_1based"] if ext else "",
                old_correct=ok,correct=q["correct"] if ext else ok,
                old_tokens=n,tokens=len(q["token_ids"]) if ext else n,
                old_nfe=fe,nfe=q["nfe"] if ext else fe,old_scoring=sc,scoring=q["scoring"] if ext else sc,
                old_loop=loop(r["text"]),loop=loop(q["text"]) if ext else loop(r["text"]),
                eos=int(q["eos"] if ext else r["eos"])))
    csvfile("per_id.csv",rows)
    for year in ("all",2024,2025,2026):
        group = [r for r in rows if year=="all" or r["year"]==year]
        ref = sum(r["nfe"] for r in group if r["mode"]=="bf16")
        for m in EXPECTED:
            g = [r for r in group if r["mode"]==m]
            ts = [r["tokens"] for r in g]
            nfe = sum(r["nfe"] for r in g)
            calls = nfe + sum(r["scoring"] for r in g)
            s = dict(year=year,mode=m,n=len(g),correct=sum(r["correct"] for r in g),
                     accuracy_pct=100*sum(r["correct"] for r in g)/len(g),
                     gained=sum(r["correct"]>r["old_correct"] for r in g),
                     lost=sum(r["correct"]<r["old_correct"] for r in g),
                     mean_tokens=statistics.mean(ts),median_tokens=statistics.median(ts),
                     cap24=sum(t==NEW for t in ts),loops=sum(r["loop"] for r in g),
                     mean_nfe=nfe/len(g),tax_nfe_pct=100*(nfe/ref-1),
                     tax_with_scoring_pct=100*(calls/ref-1),
                     mismatch=sum(r["prefix_ok"]==0 for r in g))
            summary.append(s)
            if year=="all":
                print(m, s, flush=True)
    csvfile("summary.csv",summary)
    bad=[(r["mode"],r["id"]) for r in rows if r["prefix_ok"]==0]
    print("Расхождения префикса:",bad,flush=True)
    print("Итог включает все повторы. Для ID с расхождением изменение нельзя приписать только лимиту." if bad
          else "Все 96 префиксов совпали.",flush=True)
    print("Результаты:",OUT,flush=True)

if __name__=="__main__":
    action=sys.argv[1]
    if action=="check":
        check()
    elif action=="report":
        report()
    else:
        run(action)

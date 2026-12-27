"""Audit the archived DreamReasoner QuMix adapter on real native decoder states."""
import ast
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

FULL = Path("out/aime2024/dreamreasoner8b_b32_qumix_t09_g16384_full_v1")
PILOT = Path("out/diagnostics/dream_aime_qumix_b32_t09_pilot_v1")
AUTHOR = Path("third_party/qumix/accuracy/sdar/qumix_eval.py")
RUN_HASH = "d4caf33aa27a86709fa6b8c09963e12e35790a2299b9f016e3b881e929d1d9e4"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def author_routines(path):
    # The upstream CLI executes its benchmark at import time. Load its pure functions.
    names = {"_vq","qmx_k","_asym_sq"}
    functions = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions} == names
    ns = {"torch":torch,"_VQC":{}}
    exec(compile(ast.Module(functions,type_ignores=[]),str(path),"exec"),ns)
    return ns


class EndAudit(Exception):
    pass


@torch.inference_mode()
def run(out):
    runner = next(p for p in FULL.glob("runner_*.py") if digest(p)==RUN_HASH)
    spec = importlib.util.spec_from_file_location("audited_runner",runner)
    prod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prod)
    read = prod.read
    # ID 62 reached both windows in the actual QuMix trajectory.
    item = read(FULL/"item_62.json")
    pilot = read(PILOT/"item_62.json")
    tokens = item["token_ids"]
    assert item["id"]==pilot["id"]==62 and len(tokens)>=8192 and item["block"]==32
    assert item["revision"]==pilot["revision"]==prod.REV and item["threshold"]==.9
    cal = PILOT/"calibration.pt"
    assert item["calibration_sha256"]==digest(cal)
    params = torch.load(cal,map_location="cuda",weights_only=True)
    ops = author_routines(AUTHOR)
    entries = [dict(Wqw=w,Wrw=inv,groups=[(b,(bits==b).float()[:,None,:]) for b in
               (1,2,4,8,16)],sbits=8,widen=1.,fixT=256) for w,inv,bits in params]
    opts = dict(revision=prod.REV,trust_remote_code=True,local_files_only=True)
    tok = prod.AutoTokenizer.from_pretrained(prod.MODEL,**opts)
    model = prod.AutoModelForCausalLM.from_pretrained(prod.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    ids = tok(pilot["prompt"],return_tensors="pt",add_special_tokens=False).input_ids.cuda()
    n = ids.shape[1]
    starts = {((n+offset+31)//32)*32 for offset in (1024,6208,7936)}
    expected = torch.tensor(tokens,device=model.device)
    native = model.forward
    states = {}
    report = dict(id=62,adapter_sha256=RUN_HASH,author_sha256=digest(AUTHOR),
                  calibration_sha256=digest(cal),revision=prod.REV,comparisons=[],passed=False)
    prod.save(out/"report.json",report)

    def replay(reference):
        obs = prod.Observer(model,params,n,set())
        captured = [[] for _ in params]
        pending = None
        shadow = None
        current = None
        step = 0

        def seal(cache,start,width):
            if reference:
                for i,layer in enumerate(cache.layers):
                    captured[i].append((obs.current[i].detach().cpu(),
                                        layer.values[:,:,start:].detach().cpu()))
            original_seal(cache,start,width)

        original_seal = obs.seal
        obs.seal = seal
        # The diagnostic side reads in the archived runner do not drive generation.
        obs.inspect = lambda *args: None

        def observe(block,**kw):
            nonlocal current,step,shadow,pending
            start = int(kw["position_ids"][0,0])
            if pending is not None:
                key,before = pending
                if start!=key[0]:
                    raise RuntimeError("Decoder advanced without exposing the next block state")
                revealed = (before==model.config.mask_token_id) & (block!=before)
                decisions = [(int(j),int(block[0,j])) for j in revealed[0].nonzero().flatten()]
                if reference:
                    row=report["comparisons"][-1]
                    row.update(reference_commits=decisions,commits_equal=states[key]["commits"]==decisions)
                    prod.save(out/"report.json",report)
                    if not row["commits_equal"]:
                        raise RuntimeError(f"Native commit mismatch at {key}; see report")
                else:
                    states[key]["commits"]=decisions
                pending=None
            if start>max(starts):
                raise EndAudit
            if kw["store_kv"]:
                lo=max(n,start)
                if start+block.shape[1]>lo:
                    if not torch.equal(block[0,lo-start:],expected[lo-n:start+block.shape[1]-n]):
                        raise RuntimeError(f"Saved trajectory mismatch at {start-n}")
                return obs(block,**kw)
            if current!=start:
                current,step,shadow=start,0,None
            step+=1
            if start not in starts or step>2:
                return obs(block,**kw)
            key=start,step
            if reference:
                if key not in states or not torch.equal(block.cpu(),states[key]["state"]):
                    raise RuntimeError(f"Input state mismatch at {key}")
                if shadow is None:
                    cache=kw["past_key_values"]
                    shadow=copy.copy(cache)
                    shadow.layers=[copy.copy(layer) for layer in cache.layers]
                    for i,layer in enumerate(shadow.layers):
                        k,v=(torch.cat([chunk[j] for chunk in captured[i]],2).cuda() for j in (0,1))
                        assert k.shape==layer.keys.shape and v.shape==layer.values.shape and k.shape[2]==start
                        qk=ops["qmx_k"](k.float(),entries[i],tokq=True).to(k.dtype)
                        cos,sin=model.model.rotary_emb(qk,torch.arange(start,device=k.device)[None])
                        _,layer.keys=obs.rotary(qk,qk,cos,sin)
                        layer.values=ops["_asym_sq"](v.float(),2,-1,8).to(v.dtype)
                result=native(block,**dict(kw,past_key_values=shadow))
                logits=result.logits.detach().cpu().float()
                orig=states[key]["logits"].float()
                diff=(orig-logits).abs()
                if not torch.isfinite(diff).all(): raise ValueError("Nonfinite logits")
                row=dict(offset=start-n,step=step,max_abs=float(diff.max()),total=diff.numel(),
                         different=int(diff.count_nonzero()),argmax_mismatches=int((orig.argmax(-1)!=logits.argmax(-1)).sum()),
                         input_tokens=block[0].tolist(),adapter_commits=states[key]["commits"])
                report["comparisons"].append(row)
                prod.save(out/"report.json",report)
            else:
                result=obs(block,**kw)
                states[key]=dict(state=block.cpu().clone(),logits=result.logits.detach().cpu())
            pending=key,block.clone()
            return result

        hooks=[l.self_attn.k_norm.register_forward_hook(obs.capture(i)) for i,l in enumerate(model.model.layers)]
        model.forward=observe
        try:
            model.block_diffusion_generate(input_ids=ids,max_new_tokens=16384,block_length=32,
                temperature=0.,confidence_threshold=.9,use_kv_cache=True,return_dict_in_generate=True)
        except EndAudit:
            pass
        finally:
            model.forward=native
            for hook in hooks: hook.remove()

    replay(False)
    replay(True)
    rows=report["comparisons"]
    if {r["offset"]+n for r in rows}!=starts or len(rows)!=len(states):
        raise RuntimeError("Incomplete coverage")
    report["passed"]=all(r["different"]==0 and r["commits_equal"] for r in rows)
    prod.save(out/"report.json",report)
    for row in rows:
        print(row["offset"],row["step"],"max_abs",row["max_abs"],"commits_equal",row["commits_equal"])
    print("Exact match:",report["passed"])
    if not report["passed"]: raise SystemExit(1)


if __name__=="__main__":
    run(Path(sys.argv[1]))

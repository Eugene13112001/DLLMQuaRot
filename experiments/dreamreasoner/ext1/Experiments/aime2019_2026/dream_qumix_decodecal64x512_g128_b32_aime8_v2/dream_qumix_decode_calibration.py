"""DreamReasoner port of the QuMix WikiText decoding calibration protocol."""
import hashlib
from contextlib import ExitStack
from pathlib import Path

import torch
from third_party.qumix.qumix import reference as qm

PROTOCOL = "wikitext2-train-64x512-native-bf16-decode128-b32-pre-rope-v1"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"


def wikitext_train(root):
    """Read the exact train split, bypassing legacy Hub dataset aliases."""
    import json
    import shutil
    import pyarrow.parquet as pq
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    dest = Path(root) / ("wikitext_train_" + WIKI_REV + ".parquet")
    def checked(path):
        table = pq.read_table(path, columns=["text"])
        if table.num_rows != 36718 or table.column("text").null_count:
            raise ValueError(f"Unexpected WikiText-2 raw train split in {path}")
        return Dataset(table)

    if dest.exists():
        return checked(dest)
    tmp = dest.with_suffix(".tmp")
    cache = Path("/data/hf_cache/datasets")
    for folder in sorted(cache.glob(f"*/wikitext-2-raw-v1/*/{WIKI_REV}")):
        info = folder / "dataset_info.json"
        arrow = folder / "wikitext-train.arrow"
        if arrow.is_file() and info.is_file():
            meta = json.loads(info.read_text())
            if meta.get("splits", {}).get("train", {}).get("num_examples") == 36718:
                Dataset.from_file(str(arrow)).to_parquet(str(tmp))
                break
    else:
        path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet",
                               revision=WIKI_REV, repo_type="dataset",
                               cache_dir=str(Path.home()/".cache/dream_aime/dataset_hub"))
        shutil.copyfile(path, tmp)
    checked(tmp)
    tmp.replace(dest)
    print("Verified WikiText-2 raw train:", dest, flush=True)
    return checked(dest)


def segments(tok, corpus):
    text = "\n".join(s for s in corpus["text"] if s.strip())
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if ids.numel() < 64*512:
        raise ValueError("Incomplete WikiText-2 train split")
    # Match build_calib_prompts + batch_encode_plus, including the text round trip.
    return [tok(tok.decode(block), return_tensors="pt", add_special_tokens=False)["input_ids"]
            for block in ids[:64*512].reshape(64,512)]


@torch.inference_mode()
def fit(model, prompts, budget=1.5):
    if len(prompts)!=64:
        raise ValueError("Expected 64 WikiText segments")
    layers = model.model.layers
    stats = [None]*len(layers)
    queries = {}
    calls = [0]*len(layers)
    trace = []

    def hook(layer, key):
        def collect(_, args, out):
            x = out.detach()[0].transpose(0,1).float()
            if key:
                stats[layer] = qm.accumulate_stats(stats[layer],queries.pop(layer),x)
                calls[layer] += 1
            else:
                if layer in queries:
                    raise RuntimeError("Unpaired query hook")
                queries[layer] = x
        return collect

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            for key, module in ((False,layer.self_attn.q_norm),(True,layer.self_attn.k_norm)):
                stack.callback(module.register_forward_hook(hook(i,key)).remove)
        for j, ids in enumerate(prompts):
            before = calls.copy()
            result = model.block_diffusion_generate(input_ids=ids.to(model.device),
                max_new_tokens=128,block_length=32,temperature=0.,confidence_threshold=.9,
                use_kv_cache=True,return_dict_in_generate=True)
            nfe = int(result.nfe)
            if nfe<=1 or queries or any(c-b != nfe for c,b in zip(calls,before)):
                raise RuntimeError(f"Incomplete pre-RoPE Q/K capture on segment {j}")
            trace.append(dict(segment=j,input_ids=ids[0].tolist(),nfe=nfe,
                              output_ids=result.sequences[0,ids.shape[1]:].tolist()))
            print(f"Calibration {j+1}/64 | native NFE={nfe}",flush=True)
    params = []
    for stat in stats:
        w, inv, spectrum = qm.build_basis(stat["Q"],stat["K"],stat["ntok"])
        b = qm.allocate_bits(spectrum,budget)
        if not (torch.isfinite(w).all() and torch.isfinite(inv).all()):
            raise ValueError("Nonfinite calibration basis")
        params.append((w.cpu(),inv.cpu(),b.cpu()))
    return dict(params=params,trace=trace,layer_calls=calls,
                layer_token_counts=[s["ntok"] for s in stats])


def artifact(root, model, tok, revision, corpus=None):
    path = Path(root)/"decode_calibration.pt"
    config = dict(protocol=PROTOCOL,revision=revision,key_budget=1.5,value_bits=2)
    if not path.exists():
        if corpus is None:
            corpus=wikitext_train(root)
        result = fit(model,segments(tok,corpus))
        result.update(config=config,dataset_fingerprint=getattr(corpus,"_fingerprint",None))
        tmp = path.with_suffix(".tmp")
        torch.save(result,tmp)
        tmp.replace(path)
    result = torch.load(path,map_location="cpu",weights_only=True)
    if result["config"]!=config or len(result["trace"])!=64 or len(result["params"])!=len(model.model.layers):
        raise ValueError(f"Incompatible calibration: {path}")
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return [(w.to(model.device),inv.to(model.device),b.to(model.device)) for w,inv,b in result["params"]],digest

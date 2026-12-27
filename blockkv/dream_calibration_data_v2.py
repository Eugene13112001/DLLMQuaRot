"""Freeze the calibration text and source revisions before allocating a GPU."""
import hashlib
import json
import random
import sys
from pathlib import Path


def prepare(method, directory):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    path = directory / "calibration_data.json"
    if path.exists():
        return
    sources = {}
    def dataset(repo, config, split, streaming=True):
        rev = HfApi().dataset_info(repo).sha
        sources[repo] = dict(revision=rev, config=config, split=split)
        return load_dataset(repo, config, revision=rev, split=split, streaming=streaming)

    seed = 20261201
    rng = random.Random(seed)
    if method == "star":
        rows = dataset("allenai/winogrande", "winogrande_xl", "train", False)
        data = [dict(index=i, text=rows[i]["sentence"].replace("_", rows[i]["option"+rows[i]["answer"]]))
                for i in rng.sample(range(len(rows)), 128)]
    else:
        data = {}
        def take(bucket, rows, convert, count):
            records = []
            for idx, row in enumerate(rows):
                pair = convert(row)
                if pair and len(" ".join(pair)) >= 64 and all(t.strip() for t in pair):
                    records.append(dict(index=idx, question=pair[0], answer=pair[1]))
                if len(records) == count:
                    break
            if len(records) != count:
                raise ValueError(f"{bucket}: collected {len(records)}/{count}")
            data[bucket] = records
        def chat(row):
            messages = row["messages"]
            return next(((a["content"], b["content"]) for a,b in zip(messages,messages[1:])
                         if a["role"]=="user" and b["role"]=="assistant"), None)
        def qa(row):
            choices = row["choices"]
            options = "\n".join(f"{k}. {v}" for k,v in zip(choices["label"],choices["text"]))
            if row["answerKey"] in choices["label"]:
                gold = choices["text"][choices["label"].index(row["answerKey"])]
                return (row["question"]+"\n"+options+"\nRestate the options, then give the correct answer.",
                        options+"\nThe correct answer is "+row["answerKey"]+". "+gold)
        take("c4", dataset("allenai/c4","en","train"), lambda r: ("Text",r["text"]),1000)
        take("instruction", dataset("HuggingFaceH4/ultrachat_200k",None,"train_sft"),chat,500)
        take("qa", dataset("allenai/ai2_arc","ARC-Challenge","train"),qa,300)
        take("code", dataset("code-search-net/code_search_net","python","train"),
             lambda r:(r["func_documentation_string"],r["func_code_string"]),200)
    payload = dict(seed=seed, sources=sources, data=data)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)
    print("Calibration corpus",path,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

if __name__=="__main__":
    prepare(sys.argv[1], Path(sys.argv[2]))

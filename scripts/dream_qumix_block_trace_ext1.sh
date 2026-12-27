#!/usr/bin/env bash
(
set -euo pipefail
[[ $(hostname -s) == ext1 ]] || { echo 'Нужен ext1'; exit 1; }
cd "$HOME/quantization/DLLMQuaRot"
base="$PWD/out/aime2019_2026"
src="$base/dream_qumix_decodecal64x512_g128_b32_aime8_v2"
py="$HOME/venvs/dreamreasoner-tom/bin/python"
out="$base/dream_qumix_block_trace90_v1"
mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "Очередь уже активна: $out"; exit 0; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
cat >"$out/trace.py" <<'PY'
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from statistics import median

import torch
import dream_qumix_decodecal_aime as old
from transformers import AutoModelForCausalLM, AutoTokenizer

base, src, out = map(Path, sys.argv[1:])
ids = [*range(60, 90), *range(2005, 2065)]

def read(p):
    return json.loads(p.read_bytes())

def write_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def baseline(i, year):
    for folder in (src/'bf16', *(base/f'dream_qumix_{m}_decodecal_240_v1'/'bf16' for m in ('k4v4','k2v2')), old.ARCH/str(year)/'bf16'):
        p = folder/f'item_{i}.json'
        if p.exists():
            return read(p)
    if year == 2024:
        return read(old.probe.PILOT/f'item_{i}.json')
    raise FileNotFoundError(f'BF16 reference {i}')

def loop_start(tok, tokens, text, summary, prefix):
    span = int(summary[prefix+'_suffix_chars'])
    if not span:
        return None
    boundary = len(text)-span
    lo, hi = 1, len(tokens)
    while lo < hi:
        m = (lo+hi)//2
        if len(tok.decode(tokens[:m], skip_special_tokens=True)) > boundary:
            hi = m
        else:
            lo = m+1
    return lo-1

def adapter(folder, mode, budget):
    # Read the archived adapter and the exact calibration used by this run.
    sample = read(folder/'qumix_60.json')
    assert sample['config']['key_budget'] == sample['config']['value_bits'] == budget
    files = [p for p in folder.glob('quant_runner*.py') if f'bits={budget}' in p.read_text().replace(' ', '')]
    if len(files) != 1 and budget == 2:
        files = [p for p in folder.glob('quant_runner*.py') if 'qm.quantize_values(segment_v.float())' in p.read_text().replace(' ', '')]
    if len(files) != 1:
        raise RuntimeError(f'Ambiguous archived adapter: {folder}, {files}')
    spec = importlib.util.spec_from_file_location('trace_'+mode, files[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.Observer.inspect = lambda *args: None
    for p in folder.glob('calibration*.pt'):
        with p.open('rb') as f:
            digest = hashlib.file_digest(f,'sha256').hexdigest()
        if digest == sample['calibration_sha256']:
            obj = torch.load(p, map_location='cpu', weights_only=True)
            return mod, [tuple(t.cuda() for t in layer) for layer in obj['params']], digest
    raise RuntimeError(f'Calibration hash mismatch: {folder}')

def replay(model, tok, prompt, tokens, expected_nfe, expected_eos, onset, meta, mod, params):
    x = tok(prompt, add_special_tokens=False, return_tensors='pt').input_ids.cuda()
    n = x.shape[1]
    mask = model.config.mask_token_id
    ends = model.config.eos_token_id
    stops = set(ends if isinstance(ends,list) else [ends]) | {tok.eos_token_id}
    native = model.forward
    obs = mod.Observer(model,params,n,stops) if mod else None
    hooks = [] if obs is None else [l.self_attn.k_norm.register_forward_hook(obs.capture(j)) for j,l in enumerate(model.model.layers)]
    pending = None
    events, steps, stores = {}, {}, {}
    calls = 0

    def finish(after, offset):
        nonlocal pending
        if pending is None:
            return
        off, before, probs, top, s = pending
        assert off == offset
        pending = None
        width = min(len(before),len(after))
        valid = [j for j in range(width) if 0 <= off+j < len(tokens) and before[j]==mask]
        fixed = [j for j in valid if after[j]!=mask]
        for j in fixed:
            if top[j] != after[j] or after[j] != tokens[off+j]:
                raise RuntimeError(f'Commit/logit mismatch {meta} offset={off} step={s} j={j}')
            if off+j in events:
                raise RuntimeError('Position committed twice')
            events[off+j] = (s,probs[j])
        steps[off].append(dict(step=s,masked=len(valid),fixed=len(fixed),
            masked_ge09=sum(probs[j]>=.9 for j in valid),
            fixed_below09=sum(probs[j]<.9 for j in fixed),
            sum_masked_p=sum(probs[j] for j in valid),sum_fixed_p=sum(probs[j] for j in fixed)))

    def forward(block, **kw):
        nonlocal calls,pending
        calls += 1
        off = int(kw['position_ids'][0,0])-n
        if pending is not None:
            finish(block[0].tolist(),off)
        result = (obs or native)(block,**kw)
        if kw['store_kv']:
            stores[off] = stores.get(off,0)+1
        else:
            seq = block[0].tolist()
            logits = result.logits[0].float()
            value, top = logits.max(-1)
            prob = (value-logits.logsumexp(-1)).exp()
            s = len(steps.setdefault(off,[]))+1
            pending = off,seq,prob.tolist(),top.tolist(),s
        return result

    model.forward = forward
    try:
        seq = model.block_diffusion_generate(input_ids=x,max_new_tokens=16384,block_length=32,
            confidence_threshold=.9,temperature=0.,use_kv_cache=True,return_dict_in_generate=True)
    finally:
        model.forward = native
        for h in hooks: h.remove()
    generated = seq.sequences[0,n:].tolist()
    end = next((j for j,t in enumerate(generated) if t in stops),len(generated))
    if pending is not None:
        off = pending[0]
        finish(seq.sequences[0,n+off:n+off+32].tolist(),off)
    if generated[:end]!=tokens or (end<len(generated))!=expected_eos or int(seq.nfe)!=calls or calls!=expected_nfe or len(events)!=len(tokens):
        raise RuntimeError(f'Unverified replay {meta}: coverage {len(events)}/{len(tokens)}, NFE {calls}/{expected_nfe}')
    blocks, detail = [], []
    for off, ss in sorted(steps.items()):
        a,b = max(0,off),min(len(tokens),off+32)
        if a>=b: continue
        ps = [events[j][1] for j in range(a,b)]
        phase = 'no_loop' if onset is None else 'before' if b<=onset else 'inside' if a>=onset else 'boundary'
        key = dict(**meta,block_index=len(blocks)+1,offset=off,first_token=a+1,last_token=b,
            loop_start=None if onset is None else onset+1,phase=phase)
        fixed = [v['fixed'] for v in ss]
        assert sum(fixed)==b-a
        masked = sum(v['masked'] for v in ss)
        blocks.append(dict(**key,tokens=b-a,denoise_steps=len(ss),store_calls=stores.get(off,0),
            fixed_per_step=(b-a)/len(ss),max_fixed_one_step=max(fixed),steps_fixing_multiple=sum(k>=2 for k in fixed),
            fixed_p_mean=sum(ps)/len(ps),fixed_p_median=median(ps),fixed_p_min=min(ps),
            fixed_below09=sum(p<.9 for p in ps),masked_observations=masked,
            masked_p_mean=sum(v['sum_masked_p'] for v in ss)/masked,
            masked_ge09_fraction=sum(v['masked_ge09'] for v in ss)/masked))
        detail.extend(dict(**key,**v) for v in ss)
    return blocks,detail

@torch.inference_mode()
def main():
    tasks, pre, post, _ = old.catalogue()
    tasks = {r['id']:r for r in tasks}
    opts = dict(revision=old.probe.REV,trust_remote_code=True,local_files_only=True)
    tok = AutoTokenizer.from_pretrained(old.probe.MODEL,**opts)
    model = AutoModelForCausalLM.from_pretrained(old.probe.MODEL,dtype=torch.bfloat16,**opts).cuda().eval()
    for mode in ('k2v2','bf16','k4v4'):
        folder = base/f'dream_qumix_{mode if mode!="bf16" else "k4v4"}_decodecal_240_v1'
        with (folder/'per_id_2024_2026.csv').open() as f:
            summary = {int(r['id']):r for r in csv.DictReader(f)}
        mod,params,digest = adapter(folder,mode,int(mode[1])) if mode!='bf16' else (None,None,None)
        for i in ids:
            dest = out/mode/str(i)
            if dest.is_dir(): continue
            year = tasks[i]['year']
            q = read(folder/f'qumix_{i}.json')
            prompt = pre+tasks[i]['problem']+post
            assert hashlib.sha256(prompt.encode()).hexdigest()==q['prompt_sha256']
            if mod:
                assert q['calibration_sha256']==digest
                tokens,eos,nfe = q['token_ids'],q['eos'],q['qumix_nfe']
            else:
                ref = baseline(i, year)
                tokens,eos,nfe = ref['token_ids'],q['bf16_eos'] if 'bf16_eos' in q else summary[i]['bf16_eos'].lower() in ('true','1'),q['bf16_nfe']
            onset = loop_start(tok,tokens,tok.decode(tokens,skip_special_tokens=True),summary[i],mode)
            meta = dict(year=year,id=i,mode=mode,correct=int(q['qumix_correct' if mod else 'bf16_correct']))
            blocks,detail = replay(model,tok,prompt,tokens,nfe,eos,onset,meta,mod,params)
            import tempfile
            dest.parent.mkdir(exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix='.partial_',dir=dest.parent))
            write_csv(tmp/'blocks.csv',blocks)
            write_csv(tmp/'steps.csv',detail)
            tmp.rename(dest)
            print(mode,i,'verified, blocks',len(blocks),flush=True)
        del mod,params
        torch.cuda.empty_cache()
    for name in ('blocks.csv','steps.csv'):
        tmp = out/(name+'.tmp')
        with tmp.open('w') as dst:
            first = True
            for mode in ('bf16','k4v4','k2v2'):
                for i in ids:
                    with (out/mode/str(i)/name).open() as srcfile:
                        header = next(srcfile)
                        if first: dst.write(header); first=False
                        import shutil
                        shutil.copyfileobj(srcfile,dst)
        os.replace(tmp,out/name)
    print('Verified 270 trajectories:',out,flush=True)

if __name__=='__main__': main()
PY
log=$(mktemp "$out/queue_XXXXXXXX.log")
nohup bash -s -- "$py" "$out" "$src" "$base" >"$log" 2>&1 <<'QUEUE' &
set -eu
while :; do
  while IFS=, read -r gpu free mode; do
    gpu=${gpu// /}; free=${free// /}; mode=${mode// /}
    [[ $mode == Default && $free =~ ^[0-9]+$ ]] || continue
    (( free >= 49152 )) || continue
    if CUDA_VISIBLE_DEVICES="$gpu" "$1" -c 'import torch; torch.empty(1,device="cuda")' >/dev/null 2>&1; then
      export CUDA_VISIBLE_DEVICES="$gpu"
      echo "GPU=$gpu"
      exec "$1" -u "$2/trace.py" "$4" "$3" "$2"
    fi
  done < <(nvidia-smi --query-gpu=uuid,memory.free,compute_mode --format=csv,noheader,nounits)
  echo "$(date -u -Is) waiting for Default GPU (48 GiB)"
  sleep 60
done
QUEUE
echo "PID=$! | $log"
)

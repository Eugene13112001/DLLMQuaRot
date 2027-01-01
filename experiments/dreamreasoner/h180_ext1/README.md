# H180-A/B on ext1

One shared masked-block replay per H115 context. All 1,674 inputs get a full BF16 reference and nine cache interventions per quantizer. The first 40 form an engineering pilot included in the 31,806 block evaluations. H180-C continuations and the 76 extra C contexts are outside this run.

## Reproduction

Use the H180-Offline local environment, including the archived H144 inventory module and H104 reader, H115 full archive, H162 summary and original private inputs. From the repository root run `python -B experiments/dreamreasoner/h180_ext1/inputs.py`, then `build.py` and `smoke.py` from that directory. The frozen gzip digest uses the original Python 3.13 environment. The build reuses the pinned H162 launcher and replay code. QuMix uses the observer's pre-rounding copy for Y because it overwrites the working cache in place. The other quantizer retains a separate raw cache.

Keep the private package under `~/quantization/DLLMQuaRot/out/aime2019_2026` on ext1. For the original release, start or resume from that directory with

```bash
echo '650162bce0b05f1632b279cc319c0e2664117c9e43dc1313602b11b3f80e7b6a  H180_AB_ext1.pyz' | sha256sum -c - &&
CUDA_VISIBLE_DEVICES="" "$HOME/venvs/dreamreasoner-tom/bin/python" -I -B -u H180_AB_ext1.pyz start
```

The independent queue in `dream_h180_ab_gpu7_v1` checks GPU 7 in Default mode every 45 seconds. Two readings five seconds apart must show at least 40 GiB free and utilization at or below 20%. Admission uses the existing per-UUID lock and selects only that UUID for CUDA. Up to six OOM retries with a 300-second cooldown. The disk guard checks for 20 GiB plus a safety margin during work. A disk stop needs manual resume. The queue lock and per-context hashes protect completed results on restart.

## Parallel mode on ext1

Copy `parallel34.py` into the existing `dream_h180_ab_gpu7_v1` directory. From that directory run `~/venvs/dreamreasoner-tom/bin/python -I -B -u parallel34.py manage` with the waiting GPU 7 queue PID as an optional final argument for the first handover. Use `check` instead of `manage` to validate the release and exercise two competing CPU workers in a temporary directory.

The dispatcher accepts only GPU 3 and 4 in Default mode with at least 40960 MiB free, regardless of utilization. It holds the original queue lock and gives each process a UUID lock. Job locks protect each result until the checksum marker is published. Both workers share the first 40 jobs and wait for the pilot check. The manager verifies the results and runs the original packager. Each card gets up to six OOM retries with a 300-second cooldown. The disk reserve remains 20 GiB plus 64 MiB. Resume after a disk stop using `manage` without a PID. Check `gpu[34]_dual34_*.log` and `summary.txt` for progress.

## Reading results

Monitor `queue_*.log`, `gpu7_*.log`, `summary.txt` and `results/*.done`. Each context has a gzipped JSON file. Source K4/V4 and BF16 replay must match recorded tokens, native confidence values and winning positions exactly for PASS. REVIEW is preserved separately in the status field. If either source mode has zero exact matches in the pilot, the queue exits before the rest. The other quantizer is evaluated at the identical input and need not agree with the source. Validate REVIEW rates before inference.

- The KV arrays index layer, old/recent segment, key/value, then norms of X−Y, Y−Z, X−Z, dot product of the first two differences and norm of Z. Role definitions and arm order are in the input protocol and grid.
- Each arm records native decisions and FP32 softmax geometry separately. TP is encoded as 2 × token change at the BF16 leader + position change. Position numbers are block indices. Vector entries follow the hidden-position list. Layer metrics index layer, attention/residual, masked position.
- Bound slacks are in log units. Report ties, rounding and measured violations separately. Final packaging produces per_id.csv, h180_ab.zip, its SHA-256 and FINISHED. Dense attention matrices, free continuations and downstream statistical analysis are not part of this collection.

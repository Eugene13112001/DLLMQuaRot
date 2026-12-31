# H168 — timing of arithmetic digit commitments

H168 follows H167. The frozen plan has 44 one-digit arithmetic errors and 44 matched correct observations from the same problem and quantizer. There are 23 QuMix and 21 dLLM-KVQ pairs, with 33 AIME, 9 Omni-MATH and 2 MATH pairs. These are selected examples from 19 tasks. Two control observations are reused. Some source policies reach identical states. Use task-level clustering and report a sensitivity analysis with duplicate masked inputs removed. The controls need not contain the same expression. The first pair is an explicitly selected demonstration.

## Reproduction

Run `plan.py` from the repository root with the archived local experiment tree, followed by `test_cpu.py` and `build.py`. The latter reuses the H162 launcher, queue, model pins and cache reconstruction. Keep the generated input bundle private. The server verifies 29 legacy forecasts from the original Rank files by SHA-256. The other 59 forecasts are embedded.

On ext1 the verified package resides under `~/quantization/DLLMQuaRot/out/aime2019_2026`. To resume from completed results run the following there.

```bash
echo 'd94cead352a4aa6500b4e428bb99146b712eed798bd9fedfecfcd1f6b5334e0b  H168_v2_ext1.pyz' | sha256sum -c - &&
"$HOME/venvs/dreamreasoner-tom/bin/python" -I -B -u H168_v2_ext1.pyz start
```

The runner uses one H200 at a time on GPUs 3–6, a 40 GiB admission threshold, a 20 GiB disk reserve and up to six OOM retries. Version 2 preserves the QuMix anchor across stores and tests two blocks per quantizer. Only verified local probes with identical probe code and input files are eligible for import from version 1. Incomplete directories are ignored.

## Measurements

- Same masked state and token history for BF16 and K4/V4. Check the original digit, all masked top tokens and exact recorded confidence. Flag replay drift separately.
- Hold the target masked while replaying the other observed writes. Per step and layer, attention columns contain operand digits in the current block, previous generated occurrences of the recorded integer, all 32 current positions and total prefix mass. These columns overlap. The replay contains observed future information and serves as a diagnostic only.
- Show or mask each operand digit and the full set in the active block. Nine controls have no operand digits inside this block. Earlier operands in the prefix stay fixed. For prior occurrences of the written number, mask them or change one digit per occurrence, with a second replacement for comparison. These perturbations can alter other semantics.
- Compute the correct minus alternative logit gap. For correct controls the alternative comes from the paired error, with a different digit substituted on collisions. Record per-layer normalized readouts, target vector distances and the effect of replacing one module output for the whole current block with its BF16 counterpart. Prefix K and V are separately patched one layer at a time. These effects need not add.
- Roll out from the same frozen state. A commits the recorded value now. B waits for the operand positions and uses the new prediction. C commits the arithmetically correct digit now. D waits as in B and commits the original value. Other writes on the intervention step are frozen. An empty initial write is allowed. Release takes its own step even if all operands were already visible. Check actual operand values, as generated operands may differ. All subsequent decoding follows the native quantizer with a total cap of 24,576 generated tokens. A may differ from an archived continuation using another policy.
- Identical deterministic branches share files. C coincides with A in controls. D coincides with B when the delayed value matches the original. The 352 slots therefore require fewer actual generations. Preliminary integer extraction covers AIME only. Independent final grading is needed before interpreting answer-level effects.

## Files

Under `dream_h168_mechanism_v2` see `summary.txt`, `per_id.csv`, `input/jobs.json.gz`, `input/pairs.csv`, `smoke_*.json.gz` and `results/<case><E|C>_<probe|A|B|C|D>/`. The inputs include the full token prefix and original block schedule. Each rollout includes the suffix decision trace, full token sequence and decoded output. Each probe stores the local tests in `probe.json.gz`. The final `h168_summary.zip` includes the result files and inputs. Verify its SHA-256 and `FINISHED` before reporting completion.

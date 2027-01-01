---
name: verify
description: Reproduce H181 on the archived snapshots and check integrity of the release.
---
Use the input layout in the H181 README. From the repository root run python -B experiments/dreamreasoner/h181_offline/<stage>.py for prepare, fit, stats, robust, verify and report in sequence. Check verification.json for 316 splits, 81,216 prediction rows and 164 contrasts. Inspect the native and H174 rows in sensitivity/expanded.csv separately. Confirm the local ZIP manifest before sharing. Only gram.py needs the server tensors, and the archived H181_gram.npz permits local reuse.

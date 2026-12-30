---
name: verify-h129
description: Reproduce held-out H129 scores on a local archive.
---
From the unpacked H129 archive run python -B predict.py 571 to score a pair with all probes. From the repository root with the archive unpacked to out/h129_offline, run python -B out/h129_offline/verify.py to load all saved weights, check task splits, replay both input orientations and compare AUCs. Expect 25 main and 20 additional bundles. Use single-thread BLAS. Heavy source archives are only needed for prepare.py.

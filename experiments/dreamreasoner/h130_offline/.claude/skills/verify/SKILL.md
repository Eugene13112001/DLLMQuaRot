---
name: verify-h130
description: Check the H130 paired learning curves on an unpacked local snapshot.
---
Use single-thread BLAS. In the unpacked H130 archive, run python -B verify.py to audit all 20,755 saved models and python -B predict.py 571 top2 128 13001 to check primal reconstruction. Run python -B sensitivity.py to cross-check concordance aggregation. The local snapshot contains the H129 inputs listed in inputs.json, with fit.py retained only as a provenance hash.

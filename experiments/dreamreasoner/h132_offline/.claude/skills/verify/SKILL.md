---
name: verify-h132
description: Verify the H132 saved task splits, models, predictions and transfer statistics from the local snapshot.
---
Use single-threaded BLAS. In the unpacked H132 snapshot run python -B verify.py and python -B predict.py 740. Run python -B random_control.py to regenerate and check the layer-matched random-coordinate controls. See README.md for bootstrap replication and upstream inputs.

---
name: verify-h128
description: Rebuild H128 from saved local inputs and verify both directions at recorded forks.
---
From the repository root, copy analysis.py, verify.py, bundle.py and README.md to out/h128_offline. Use one BLAS thread. Keep the prior H123 and H127 manifests, H107 pairs and Downloads/h123a.zip available.
Run python -B out/h128_offline/analysis.py followed by python -B out/h128_offline/verify.py and python -B out/h128_offline/bundle.py. Check the PASS line for 3401 envelopes and 3375 H107 comparisons. Check the 18 rows of verified_tests.csv and the ZIP hash against the sidecar in Downloads. The archive is a local snapshot.

# H123-A

Run launch.sh under Bash on ext1. It contains both the queue and the worker. No checkout changes are required on the server. Uses the existing H94 archive, H35 bundle and pinned DreamReasoner environment. An interrupted launch can be resumed with the identical script. The GPU worker requires an H200 on GPU 3–6 in Default mode with at least 40 GiB free. It never signals other experiments.

The CPU preflight checks all 148 source records, keeps 129 and schedules 16 A runs plus up to three conditional E runs. A is regenerated on the logged history of B. Exact equality covers recorded choices, token IDs, masks and probabilities through the fork input. It cannot certify unlogged tensor equality. The worker aborts on detected replay drift. Archive completion is marked by FINISHED containing the SHA-256 of h123a.zip. Missing boxed answers need review.

Run python -B test_cpu.py locally with the original h94.zip in Downloads and the sibling h123_offline/results/H94_repair.csv. This test exercises synthetic trace replay, forced values, reuse, resumption and packaging. It does not evaluate model quality or GPU behavior.

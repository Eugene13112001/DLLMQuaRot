# H123-B matched pilot

Run launch.sh under Bash on ext1. The dispatcher takes a separate H123-B lock and waits for H123-A to release its queue lock and publish FINISHED. It checks the SHA256, ZIP integrity and 148 completion entries before processing H115-Full. If A is absent or stopped, resume A with its own launcher. B will continue waiting without allocating a GPU. Repeating the B command resumes verified results. The launcher never signals other experiments.

The embedded plan comes from the matched24 rows of H123-Offline replay_keys.csv. It covers 12 Omni-MATH and 12 LiveCodeBench tasks. Each task has both quantizers and four forks per quantizer from Pure or Mixed crossed with confidence at most 0.30 or above 0.30. The sample was selected for coverage. Treat the 24 tasks as the paired units for inference.

Each A reuses the native H115 trace. B opens the unique full BF16 winner at one decision using the K4/V4 token. C follows B until the deferred position is filled and preserves its pre-fork token. E does the analogous operation for A. An unchanged value permits an exact alias. The initial budget is 192 B plus 90 E plus up to 192 C. The worker checks logged decisions, candidate tokens, probabilities, masks and forced values. Unlogged tensor equality cannot be certified. Detected drift stops the queue.

One Default H200 on GPU 3–6, 40 GiB free, up to six OOM retries, 20 GiB disk reserve, cap 24576. Uses the pinned local H94 and H35 engine, H115-Full archive, calibration and policy. Outputs go to out/aime2019_2026/dream_h123b_matched24_24576_v1. The final h123b.zip contains per_id.csv, pairs.csv, decoded continuations, trace files, teacher records, metadata, scripts and SHA256.txt. FINISHED contains the archive digest. Evaluation of answers is separate. Generated code is never executed here.

Run python -B test_cpu.py for synthetic checks. Supply an additional directory argument containing h94.zip and h115_full.zip for verification of all 192 forks and 102 identical E continuations. The CPU test uses temporary files, disables the disk guard only in the test instance and does not load the model.

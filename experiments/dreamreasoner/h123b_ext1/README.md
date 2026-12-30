# H123-B matched pilot

Run launch.sh under Bash on ext1. The dispatcher takes a separate H123-B lock and waits for H123-A to release its queue lock and publish FINISHED. It checks the SHA256, ZIP integrity and 148 completion entries before processing H115-Full. If A is absent or stopped, resume A with its own launcher. B will continue waiting without allocating a GPU. Repeating the B command resumes verified results. The launcher never signals other experiments.

The embedded plan comes from the matched24 rows of H123-Offline replay_keys.csv. It covers 12 Omni-MATH and 12 LiveCodeBench tasks. Each task has both quantizers and four forks per quantizer from Pure or Mixed crossed with confidence at most 0.30 or above 0.30. The sample was selected for coverage. Treat the 24 tasks as the paired units for inference.

Each A reuses the native H115 trace. B opens the unique full BF16 winner at one decision using the K4/V4 token. C follows B until the deferred position is filled and preserves its pre-fork token. E does the analogous operation for A. An unchanged value permits an exact alias. The initial budget is 192 B plus 90 E plus up to 192 C. The worker checks logged decisions, candidate tokens, probabilities, masks and forced values. Unlogged tensor equality cannot be certified. Detected drift stops the queue.

One Default H200 on GPU 3–6, 40 GiB free, up to six OOM retries, 20 GiB disk reserve, cap 24576. Uses the pinned local H94 and H35 engine, H115-Full archive, calibration and policy. Outputs go to out/aime2019_2026/dream_h123b_matched24_24576_v1. The final h123b.zip contains per_id.csv, pairs.csv, decoded continuations, trace files, teacher records, metadata, scripts and SHA256.txt. FINISHED contains the archive digest. Evaluation of answers is separate. Generated code is never executed here.

Run python -B test_cpu.py for synthetic checks. Supply an additional directory argument containing h94.zip and h115_full.zip for verification of all 192 forks and 102 identical E continuations. The CPU test uses temporary files, disables the disk guard only in the test instance and does not load the model.

## Parallel handover on ext1

Run multi.py from a fresh private subdirectory of the original output directory with the original launcher environment, Python -B -P -u, the absolute output directory and manage. Set CUDA_VISIBLE_DEVICES empty in the manager. The script is pinned to the original worker, plan and queue. H123-A must already have been validated by H123-B and READY must exist. Keep the existing worker.py unchanged because its hash is part of every published record.

The supervisor validates published records and tests Linux process handover on its own child. For an active serial worker it waits for atomic completion of a generation, checks the exact process, parent, locks, GPU log and record, then retires only that worker. It waits for the serial queue lock before starting parallel work. When a new branch has already started it waits for another boundary. An unrecognized owner of the queue lock is never killed. Inspect the supervisor log if waiting persists.

Each GPU inherits a UUID lock and the queue leases. Workers serialize B, C and E within a fork via flock and re-read committed results after claiming. GPU errors recognized as OOM incur a 300 s per-device cooldown. Other errors drain the remaining workers at branch boundaries. The supervisor owns global reports and reuses the original archive writer after all workers exit. Keep multi directories for logs and backups. Rerun from a fresh launch directory to resume. Test scheduling with python -B test_multi.py. Test results are synthetic and do not measure throughput or generation quality.

---
name: verify-h131-pilot
description: Verify the H131 launch payload and resume checks without GPU launches.
---
With local H131 inputs under out/h131_offline, copy scripts into out/h131_ext1 and run python -B build.py then python -B check.py there. Validate the generated launcher with bash -n. CPU fixtures cover four local branches, resume and corruption. Do not treat fixtures as GPU results.

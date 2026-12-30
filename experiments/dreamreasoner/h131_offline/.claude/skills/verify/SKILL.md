---
name: verify-h131
description: Audit selected forks and replay budgets from the local H131 archive.
---
In the unpacked H131 archive run python -B verify.py for the 44 traces, 1052 plan records and 269 recovered pairs. Recreate schedules with python -B plan.py and python -B options.py before rechecking. The public code snapshot contains summaries. Input traces, exact forks and BF16 vectors stay local.

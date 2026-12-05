# Observation Refresh Equivalence Check

Run: `stage1-observation-refresh-probe-20261003-host80-gpu0`.
Pinned LIBERO-Spatial tasks 0/1/2/9; 24 scripted steps per task after settling;
two cameras; 192 camera records. Simulator-only GPU rendering, no VLA model or training.

Result: **not equivalent**. Both cameras changed across the scripted trajectory.
All 96 primary and 96 wrist RGB samples differed from a forced refresh; all depth
samples also differed. Simulator time was unchanged by the refresh in every sample.
Maximum normalized-depth absolute differences were 0.0087342 (primary) and
0.1074869 (wrist). These are depth-buffer values, not distances in meters.

Raw arrays were copied before refresh to prevent borrowed-buffer mutations from
hiding differences. Mean forced-refresh time for both cameras was 2.0008 ms;
probe elapsed time was 14.30 s. Exit code 1 reflects the failed equivalence
criterion, rather than an execution exception; `complete` is true in the result.

Conclusion: do not substitute step-returned observations for the current forced
geometry refresh as a semantics-preserving performance optimization. The precise
cause of the observation differences remains unverified. Preserve the existing
capture path while optimising work around it.

Result data: `artifacts/remote/stage1-observation-refresh-probe-20261003-host80-gpu0/result.json`.
Verified the probe exited; GPU 0 returned to 35 MiB used, 24101 MiB free, 0% utilization,
with no compute processes listed. Other users' processes were left untouched.

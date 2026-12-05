# GeoReuse staging and duration audit, 2 December 2026

The preparation record and independent integrity audit agree on 25 files and **15,939,159,399 bytes** per fresh private checkpoint. The dated three-condition draft independently declares the same total for its three copies. Lab host `.80` reports **100%** shared-mount usage and **96,684,998,656 bytes available**, down 9,419,358,208 bytes from the earlier 106,104,356,864-byte poll. The NFS figure gives arithmetic space before other writes and does not establish a user quota or staging allocation.

| Scope | Fresh copies | Checkpoint bytes | Arithmetic balance at poll |
| --- | ---: | ---: | ---: |
| Observer-off/on control | 2 | 31,878,318,798 | 64,806,679,858 |
| Three-condition comparison | 3 | 47,817,478,197 | 48,867,520,459 |
| Both, retaining every copy | 5 | 79,695,796,995 | 16,989,201,661 |

The previous single-copy operation took **91.33 s** after source pre-verification. The accepted initialization-only witness took **277.65 s**. The older cache-epoch production comparison took **888 s across twelve invocations** on a different run configuration. These samples cover different scopes and do not establish a complete run deadline. The pinned upstream evaluator caps LIBERO-Spatial episodes at 220 active steps plus the draft's 10 settle steps. Eight actions per returned chunk would give at most 28 queries before that cap. Shorter chunks can increase the query count, so 28 is conditional and should not be used as an unconditional time budget.

The local CPU audit verified the preparation-to-integrity digest binding and the pinned upstream evaluator SHA. No experiment code changed. Sources were `artifacts/remote/stage1-private-preparation-20261201T1212Z/preparation-status.json` (`a561899663f066cb147eae8ef97d7b7fc84e5596e7afbeefc837b82951f25da3`), `artifacts/remote/stage1-policy-gpu-init-20261201T1220Z/launch_status.json` (`666d730947312975f0cafa3c00329cd9dce677f461e477a3679931ab680033f3`), and `artifacts/cpu/stage1-comparison-draft-20261201T2310Z/draft.json` (`f7eaa041d5a89991499dad601edb1254b86d097125bfb83a7f5fce97bb8aaa56`).

Read-only `.80` check found recorded PIDs `1767590`, `1770788`, `1770800`, `1882733`, `1882734`, `1884100`, `1884101`, `1885801`, `1885802`, `1896125`, and `1896126` absent. Last owned evaluator was the CPU import audit at `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1913Z`, supervisor PID `1896125` and worker PID `1896126`, both exited 0. Last owned GPU witness was `/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`, launcher PID `1770788` and worker PID `1770800`, both exited 0 with recorded GPU release. No new staging, remote writes, model, or GPU jobs took place.

Stage 1 remains uncertified with **5 PASS and 3 UNKNOWN**. The requested decision remains separate authorization for the faithful live observer-off/on control, or existing comparable evidence tied to the current observer. Independent capacity and worst-case duration verification and the frozen protocol remain prerequisites for the comparison. The storage audit does not change launch authorization or the historical measured result.

Every storage poll on `.80` found the same recorded PIDs absent. The two-episode control decision remains pending.

| UTC wake | Available bytes | Five-copy balance before overhead |
| --- | ---: | ---: |
| 00:33 | 94,706,335,744 | 15,010,538,749 |
| 00:54 | 93,038,051,328 | 13,342,254,333 |
| 01:15 | 91,845,820,416 | 12,150,023,421 |
| 01:35 | 87,613,767,680 | 7,917,970,685 |
| 01:56 | 83,067,142,144 | 3,371,345,149 |
| 02:17 | 75,287,756,800 | −4,408,040,195 |
| 02:37 | 68,648,173,568 | −11,047,623,427 |
| 02:59 | 65,299,021,824 | −14,396,775,171 |
| 03:19 | 64,491,618,304 | −15,204,178,691 |
| 03:40 | 62,851,645,440 | −16,844,151,555 |
| 04:00 | 88,553,291,776 | 8,857,494,781 |
| 04:21 | 87,175,462,912 | 7,479,665,917 |
| 04:41 | 186,238,631,936 | 106,542,834,941 |
| 05:02 | 183,370,776,576 | 103,674,979,581 |
| 05:23 | 181,171,912,704 | 101,476,115,709 |

The 05:23 reading showed 181.17 GB available at 99% usage, with about 101.48 GB remaining after the 79,695,796,995-byte checkpoint arithmetic and before caches, logs, or other writes. This is a shared-mount reading. Quota, headroom, and full run duration remain unverified. The checkpoint source and the runs directory share the same NFS 4.2 mount on `.80`. The latest check did not stage a copy, run a test, or start an owned job.

One contained copy-on-write probe used `cp --reflink=always` and a 4 KiB fixture under `/rhome/satyam/projects/georeuse-vla/runs/stage1-storage-reflink-probe-20261202T0237Z`. The clone returned exit 1 with `Operation not supported`. The fixture, zero-byte destination and stderr were retained and hash-checked. The SHA-256 values were `a2e659dacb4691e887ac0139f8893d04764ee197d70fb73d3190d56113d18e3e`, `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`, and `03e2cc0f4f874dfdd3fc38ae2164be91d4b3e4ab1bb718fa137089395fdec074`, respectively. Both foreground SSH commands returned. No owned runner PID is active and no model files were copied or opened. The current staging budget still needs a verified allocation for physical copies. No source or gate changes were made.

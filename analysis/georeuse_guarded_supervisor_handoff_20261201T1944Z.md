# GeoReuse guarded comparison supervisor, 1 December 2026

The new supervisor entry checks the independently pinned eight-gate
ledger, frozen same-GPU handoff, case inputs, inventory, and immediate
device and host state. The worker rechecks the ledger, owns its
run-local cache and LIBERO config, pins its imports, and connects the
existing private evaluator to the actual Python and full-policy
readers. It closes both observers and records their status even when
the evaluator raises. The supervisor reaps its child, checks release
on the same physical GPU, and writes an evidence manifest only after
the required ownership and policy status files pass. The existing
mirror and receipt checker remains the authority for the next case.

210 focused CPU tests passed. New tests use the actual current gate
record to verify that both the supervisor and the worker refuse
before starting work. A real short CPU stand-in verified process
exit, bounded observation, and evidence creation with simulated GPU
state. A simulated foreign occupant prevented manifest creation and
preserved the exit observation. The initial fixture needed its
declared repo working directory created before spawn. The new
supervisor entry also passed its CLI smoke. The actual policy worker
and supervisor path have yet to be exercised in a live GPU case.

| Local file | SHA-256 |
| --- | --- |
| `analysis/stage1_matched_gpu_supervisor.py` | `92df64d7cbb16b6b77e56692e876106ad0c404b53168125412731916839dabe2` |
| `analysis/stage1_matched_case_worker.py` | `39d207099e20daee27df2c706346bb7e24ff5975086b0b9a9788711d5052f5d9` |
| `baselines/vla_cache/run_libero_matched_policy.py` | `6720ec84e34966016bb245c3431ae6b262fbff6299cd8d14b5ad3e1fed9c2bff` |
| `tests/test_stage1_matched_gpu_supervisor.py` | `8af3af157a2ed5768e6bb7ea1da637e934219998d98b89be0dcfb4dc375aed3c` |

## Lab and readiness

Read-only SSH on `143.248.201.80` confirmed all recorded PIDs absent:
`1767590`, `1770788`, `1770800`, `1882733`, `1882734`,
`1884100`, `1884101`, `1885801`, `1885802`, `1896125` and
`1896126`. The last owned lab job was the successful CPU import audit
under
`/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1913Z`.
Supervisor PID `1896125` and worker PID `1896126` exited 0. All
seven archived audit files passed a fresh SHA-256 check. There are
no active owned jobs. No new lab process, remote write, checkpoint
preparation, model initialization or inference occurred this wake.

The latest .80 filesystem reading was 132,500,160,512 bytes available
at 99% usage. Three known-size private copies would consume
47,817,478,197 bytes before logs and other writes. Quota and full
matched duration remain unverified.

The next work is to prepare and verify the actual worker and
supervisor input packet. The packet needs the already verified
Python book relocated to the exact new run paths, full-policy and
loader pins, and case-specific plan, inventory and shared state
declarations. The current ledger still blocks launch with
**5 PASS, 3 UNKNOWN**. The open gates are live query noninterference,
staging capacity and duration, and the final run-specific protocol.
Matched live attempts and completions remain zero. Formal Stage 1
remains uncertified. The latest measured GeoReuse result remains
**+2.39 ms/query** versus official VLA-Cache with **24/24 successes each**.

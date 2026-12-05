# GeoReuse Python endpoint binding, 1 December 2026

The last owned job is still the accepted initialization-only witness on .80.
The recorded launcher PID `1770788` and witness PID `1770800` are absent on
that host. Exit code 0 and GPU release remain recorded under
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
All seven files in its local mirror passed SHA-256 checks. This wake issued
read-only source and process checks, with no remote writes or GPU/model run.

## Verified work

- The scoped GeoReuse timing entry now accepts a programmatic Python reference
  check at two points. It runs before original initialization and again before
  the prediction wrapper is installed. The check can give the existing
  `PythonReferenceWitness` exactly the two action wrappers and one wrapper
  each for rendering, video and selection. Each wrapper must occupy the
  expected slot, link to the independently declared predecessor, and use the
  exact nested code and namespace of its independently compiled factory.
- The private-entry CPU fixture ran both checks, the mock loader, and the
  full timed rollout, then revalidated the original exports after cleanup.
  Wrong-original and wrong-factory controls both stopped before initializer
  invocation and restored their owned slots. A first fixture attempt exposed
  a wider frozen `genericpath` dependency when pinning the whole entry as a
  factory. The video installer is now a dedicated factory, and the narrower
  fixture passes without weakening the source witness.
- The static endpoint delta has 8 export/factory records and 7 source pins.
  It records the exact upstream alias chain. In particular, the selection
  hook patches `openvla_utils.task_relevant_selection`, whose original
  function comes from `vla_cache_utils.py` at line 151. The .80 worktree's
  hash matched the pinned upstream commit object and the local mirror:
  `d5330c565feabcb3845bdff43925b988315cf0dd70a68d58b0d7327139651447`.
  The endpoint delta at
  `analysis/stage1_georeuse_python_endpoint_delta_20261201T1417Z.json` has
  digest `d2618f3034396c95fb153789eddd8a316d886c9e9339649a34f13b99d3bfacec`.
- 158 unittest and 35 pytest cases passed. The geometry algorithm and
  candidate KV kernels were unchanged.

## Local changes

- `baselines/vla_cache/run_libero_subset_eval.py`
  (`2a6ab29fe6938ce2cc7e2788b5faf633d1cbc85bbf7c95055f0a1e70970f106a`).
- `baselines/vla_cache/run_libero_baseline_timing.py`
  (`fc4e52756c22a74a11f4787e7e6d9397bb6d5ee915be00d48bcf04e0e4b5312d`).
- CPU regressions in `tests/test_baseline_timing_entry.py` and
  `tests/test_baseline_private_entry.py`. Added the static endpoint delta
  and a small pinned upstream file mirror in
  `artifacts/remote/georeuse-python-endpoints-20261201T1417Z`.

The endpoint delta is an input to the next book. The new comparison
connection must bind the independent class/global references and original
private observer wrappers together with this candidate tuple, and verify
the runtime source and containment effects. The October launcher and the
accepted v6 witness reference are preserved. Capacity and the three-condition
launch protocol still need independent run-specific evidence. The ledger
remains 5 PASS, 3 UNKNOWN. There is no new end-to-end measurement or
formal certification.

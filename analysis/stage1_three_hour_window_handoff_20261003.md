# Three-Hour Window Handoff

Prepared: 3 October 2026, 16:01 KST. Authorized window ends 16:16:22 KST.
This is a status snapshot, not a claim that the whole project is complete.
Execution closeout verified at16:13KST; no further experiment or runtime edit
will launch in this window. Authorization expires16:16:22KST and is not extended.

## Measured Progress

Four scoped runtime refinements were implemented and validated: KV copy/selection
bookkeeping, geometry scalar finite checks, private-buffer depth conversion and
SE3 validation. Geometry selection, wrist-risk policy, snapshot ordering and
mandatory fresh sensor capture were retained.

| Completed production comparison | Matched GeoReuse overhead |
|---|---:|
| Starting trace-off production profile | +8.57 ms |
| KV copy and selection optimization | +6.49 ms |
| Scalar finite checks | +4.67 ms |
| Private depth buffer | +3.52 ms |
| SE3 validation | +3.31 ms |

All compared conditions retain official24/24 and GeoReuse24/24 episode successes
on tasks0/1/2/9 and seeds7/11/13 with two deterministic timing repeats. This is
limited subset parity, not statistically established full-benchmark equivalence.
Sequential overhead differences are descriptive, not isolated causal ablations.
Latest warmed official/GeoReuse means are211.40/214.45ms. GeoReuse is still slower;
the required positive latency-quality Pareto improvement remains outstanding.

Reports, source snapshots and raw outcomes are mirrored locally. Consolidated
evidence: `analysis/stage1_optimization_progress_20261003.md/json/png`.

## Diagnostics and Deferred Candidates

- Forced observation refresh cannot be replaced by raw step observations: all192
  tested RGB/depth samples differed. No shortcut integrated.
- Calibration, single-pass filter and risk-summary candidates showed small
  component savings and were not integrated merely to claim progress.
- Synthetic GPU KV application diagnosis found approximately1.06-1.25ms full
  application at tested nonempty move counts. This is not full-query attribution.
- CUDA profiler found120kernel launches per48move call, approximately0.42ms summed
  device durations. Profiler CPU annotation timings were inflated and not treated
  as production latency; overlapping operator/kernel/API summaries were not added.
- TorchScript copy-loop candidate matched48CPU+48GPU snapshot configurations.
  Copy-only paired savings were0.073-0.082ms for1/8/48moves, with a0.021ms empty
  regression and no meaningful128move improvement. Remains analysis only.

## New Baseline Protocol Finding

The pinned upstream rollout assigns current frames to `prev_images` while passing
a cache from the previous model query. CPU-only execution of the unmodified
rollout AST with fake dependencies confirms six current-as-previous samples and
four mismatches among four cached camera samples. Local/server audit data agree.
It does not measure actual model-input pixels, detector behavior, quality or latency.

Existing episode masks are smaller for GeoReuse: primary32.13%official versus
30.63%GeoReuse; wrist33.47%versus31.10%. These printed mask means include warmups
and initial queries and do not measure saved FLOPs or recovered geometric reuse.

Detailed source evidence, limitations and raw data:
`analysis/stage1_temporal_reuse_audit_20261003.md`.
Faithful upstream runs remain preserved. No baseline was silently corrected.
This is protocol correctness work, not a new GeoReuse contribution by itself.

## Verification and Safety

Final contained server CPU suite:179tests+53subtests passed in3.16s. All eight
production hashes match the latest completed run. Original specification SHA
remains3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6.

Recorded completed runner PIDs2339027/2379338/2385881/2396257 are absent. Read-only
.80 check at approximately16:00KST: GPU0 has35MiBused/24101MiBfree/0%utilization,
and no compute processes are reported on that host's GPUs. No own GPU job remains.
No training, long job, process interference or new full profile after15:45KST.
All remote project writes stayed under the project root in this final audit.
At16:13KST, all eight runtime hashes and the immutable original SHA were rechecked,
recorded runners remained absent, GPU0 occupancy was unchanged and the host still
reported no compute occupants. No running own job requires follow-up monitoring.

## Next Research Work

1. Trace actual preprocessed model current/previous/cache-epoch images in a
   separately named diagnostic. Preserve fresh geometry sensors and cache resets.
2. Define and test a separate corrected-temporal control with previous-query
   epochs, action chunks, episode resets and both cameras. Keep faithful upstream.
3. Run matched quality/latency comparisons under the two explicit baseline
   protocols only with fresh occupancy checks and applicable authorization.
4. Measure geometric reuse recovered beyond the upstream static candidate pool,
   then evaluate cache boundaries and positional transport toward actual positive
   end-to-end speedup. Complete the original multi-model/simulator/robot scope.

Remaining window: evidence handoff only, no duplicate experiments or speculative
runtime changes. Stop new actions at16:16:22KST; the bounded heartbeat expires then.

# Decoder Boundary Evidence Decision

10 October 2026, renewed window 20:19:33 KST to 11 October 01:19:33 KST.
This pass used local CPU comparison of existing tensors and read-only SSH source
preservation. It launched no new model, renderer, rollout, training or GPU job.

## Decision

The completed decoder capture has valid exact replay controls. Registered
discrepancies are meaningful for retained primary-camera layer-2 states under the
stated static-world patch-center assumptions. They do not support expanded reuse
or intervention evaluation: this boundary contains no retained wrist states and
no moved retained matches. The broader Stage 1 milestone is not newly declared
complete by this diagnostic. The immutable specification's Stage 1 exit is
reproducible VLA-Cache/full-inference baselines, not a speedup requirement; an
explicit baseline exit audit remains separate from later geometry/frontier work.

## Verified Capture And Preservation

- Exact run: `stage1-decoder-boundary-20261004-host81-gpu1-1710`.
- Recorded UTC interval: `2026-10-04T08:07:18Z` to `08:08:26Z`, 68 seconds.
- Exit code 0; task 0, seed 7, one trial, success 1/1. This trial is an observation
  diagnostic, not an independent quality study.
- Local/server mirror: all 84 files match byte counts and SHA-256; total
  1,620,061,031 bytes. Full raw mirror stays unchanged.
- All 24 unique loaded source files and 39 launch source pins match current
  remote bytes. The union of 50 files is preserved at
  `artifacts/remote/decoder_capture_loaded_sources_20261010` with original paths
  relative to the allowed remote root. The previous missing-source blocker is
  resolved. These checks establish content equality, not new frame origins.
- Runner PID 1688773 is absent on .81 on 10 October. Prior handoff reported
  release after the 4 October run. The raw mirror contains no post-run GPU CSV;
  that historical release observation is not independently recoverable from the
  mirror. Current GPU occupancy is a separate observation, not old-run evidence.
- Original specification SHA-256 remains
  `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

## Controls And Association

All 156 checks pass at exact tensor equality, maximum absolute discrepancy zero:

- q0: full-fresh prefix KV layers 0-2 and layer-2 hidden output, dense positions.
- q1-q9: unpruned full-fresh layers 0-1 KV; conditioned layer-2 hidden and
  post-write key/value; untouched conditioned layers 0-1; actual sparse positions.
- All ten dense decoder visual segments equal their captured projector tensors.
- All ten query identities, prefix provisional/committed slot records, RGB and
  actual feature associations pass. The decoder snapshots contain three layers;
  the final slot trace contains all layers. Comparison uses this declared prefix.
- All ten action/RGB pairs match existing same-protocol 1528 evidence. This is an
  output noninterference control, not cross-run assignment of poses or timestamps.
- Twenty same-query camera/frame/feature joins and twenty geometric identity
  controls (256 patch pairs each) pass using the saved renderer ray bridge.

Captured replay used PyTorch 2.2.0+cu121 and BF16. Analysis used local PyTorch
2.11.0+cu128 with CUDA hidden; it loaded and compared saved tensors only. No
decoder was recomputed under the newer runtime.

## Supported Numerical Result

There are 603 unforwarded visual slot/query observations at layer 2, all primary.
All 603 OLD key/value states exactly match their witnessed original computation
and remain unchanged across the current boundary. All pass the original-sample
depth/crop/ray checks; no geometric exclusion occurs in this retained subset.
All registered targets equal original positions; geometry adds no transport here.
There are zero retained nonvisual observations and zero retained wrist slots.

| State comparison | Observations | Mean relative L2 | P95 | Maximum |
|---|---:|---:|---:|---:|
| OLD primary values vs current full-fresh prefix | 603 | 0.511988 | 0.863649 | 1.110163 |
| OLD primary native keys at the same position | 603 | 0.127776 | 0.211786 | 0.388180 |
| Forwarded primary hidden vs full-fresh prefix | 1701 | 0.002924 | 0.004664 | 0.019716 |
| Forwarded wrist hidden vs full-fresh prefix | 2304 | 0.002292 | 0.003622 | 0.006529 |

All-head KV vectors are flattened per visual token for these metrics. Relative
L2 divides by the target norm. Forwarded comparisons retain actual sparse/cache
conditioning versus the full-fresh unpruned prefix on current dense embeddings;
they are not full-model/logit/action references. The other 837 forwarded hidden
observations are nonvisual and remain in the raw per-position report.

| Source age, queries | Observations | Mean value relative L2 | P95 |
|---|---:|---:|---:|
| 1 | 163 | 0.330465 | 0.660635 |
| 2 | 119 | 0.504850 | 0.825184 |
| 3 | 83 | 0.587630 | 0.915726 |
| 4 | 66 | 0.596154 | 0.894070 |
| 5 | 59 | 0.590183 | 0.842926 |
| 6 | 49 | 0.591105 | 0.881289 |
| 7 | 29 | 0.652252 | 0.927598 |
| 8 | 20 | 0.741625 | 0.952328 |
| 9 | 15 | 0.608920 | 0.839655 |

Counts repeat slots across queries and are not independent samples, unique visual
tokens or saved FLOPs. These strata are descriptive, not a causal age experiment.

## Limits And Next Work

The current planned decoder evidence tasks are closed: source preservation,
exact controls, supported registered errors and adverse tails. No duplicate
capture is justified to fill the missing wrist denominator. No tuning occurred.

Before certifying the broader Stage 1 exit, audit existing full-inference and
VLA-Cache baseline artifacts against the original specification and record the
exact remaining acceptance gap. The earlier bounded no-cache/cache comparison
was 6/6 each; corrected production official/GeoReuse comparison was 24/24 each
on its selected tasks, with +2.39249 ms overhead. These are different comparisons.

For later geometry/frontier research, moved KV transport still needs a supported
reference and separately validated positional rebasing, source/target visibility
and dynamic identity, followed by a predeclared controlled intervention protocol.
Deeper layers and full-model/action effects are not measured here. The preserved
wrist risk policy must not be changed merely to create moved retained examples.

No neural safety, quality parity, FLOPs reduction, novelty or speedup is established.
Latest production result remains +2.39249 ms overhead.

## Artifacts And Verification

- `analysis/stage1_decoder_evidence_verified_20261010.json`: remote/local manifest
  and launch/loaded-source pins.
- `analysis/stage1_decoder_controls_validated_20261010.json`: all exact checks.
- `analysis/stage1_decoder_shadow_validated_20261010.json`: all candidate/forwarded
  rows, camera/query/age strata, exclusions and limitations.
- Initial controls/shadow JSONs remain preserved. The first analyzer association
  failure compared whole envelopes and all layers rather than the declared common
  fields/prefix; corrected with a focused schema rejection test. No control
  tolerance changed. An initial source-fetch invocation selected system Python;
  retried successfully with the explicit project interpreter, with no remote writes.
- Nineteen focused CPU tests pass, including exact-error rejection, hashes/layouts,
  unknown/transported provenance, sparse positions, mixed-epoch target collisions,
  common-field/prefix association and unchanged input values. Ruff passes all five
  added files. Full historical production suite was not rerun for analysis-only edits.
- The same nineteen tests also pass in the original remote model environment
  (0.127 seconds), with CUDA hidden and temporary/cache outputs contained under
  the project. An initial test import-path collision is preserved in
  `stage1_decoder_analysis_remote_cpu_20261010.txt`; explicit test paths resolve it.
  All sixteen delivered file hashes and all fifty remote archived source hashes
  match local bytes. Remote test and verification records are retained separately.
- Control analyzer SHA-256:
  `d3c89957d7d0c7f318d794cb9eb2d57fb6a88c782723b851ea78211f3ff1465b`.
- Shadow analyzer SHA-256:
  `6dc13fbf6bb904d1e52b13c0b4eb063591aecc549884314d39b0a1c8d9cb9dea`.
- Validated shadow JSON SHA-256:
  `1e20b9f7e4e0e66d796d9f49970565883f8a1aec7eb4784677179da71603a330`.

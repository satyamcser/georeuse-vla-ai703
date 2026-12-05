# Stage 1 Baseline Acceptance Decision

10 October 2026, authorized decoder-closure window. CPU/offline artifact audit
and read-only SSH only. No new model, rollout, renderer, training or GPU job.

## Decision

The decoder evidence tasks are complete. The original Stage 1 baseline exit is
**not yet certified**. The immutable specification defines Stage 1 as reproducing
VLA-Cache/full-inference results within acceptable tolerance (line 1948), whereas
positive end-to-end speedup is Stage 5. These milestones must not be conflated.

The missing baseline evidence is broader full-inference coverage and an explicit
reference/acceptance contract. Running another decoder diagnostic would not
resolve either gap. No tolerance has been selected retrospectively to make the
current observations pass.

## Verified Evidence

The four-run 29 September paired pilot has raw episode outcomes agreeing with
its summaries, matched model/evaluation settings, and no duplicated condition:

| Condition | Tasks | Seeds | Trials per task/seed | Successes |
|---|---|---|---|---|
| Full inference, cache disabled | 0,1,2 | 7,13 | 1 | 6/6 |
| Pinned VLA-Cache | 0,1,2 | 7,13 | 1 | 6/6 |

All 17 files in this pilot mirror are hashed in the audit. The recorded settings
include the same OpenVLA-OFT LIBERO-Spatial checkpoint, center crop, two cameras,
256-pixel environment images, eight-action chunks, proprioception and L1 head.
Only seed, cache enablement and output-label/path metadata differ.

The pinned evaluator selects `initial_states[episode_idx]` under `DEFAULT`.
With one trial, both seed runs select index 0 for each task: three distinct
task/initial-state indices per condition, not six distinct initial states. This
is a source-based inference about index selection, not a comparison of saved
initial-state arrays or proof that changing seeds has no effect. Do not treat
these records as six independent quality samples or pool the earlier smoke runs
to inflate coverage. A naive binomial interval would not establish parity here.

Temporal protocol is absent from the historical pilot summaries. Existing pinned
source and the temporal audit establish the historical faithful-upstream
bookkeeping; the pilot is not relabelled as a corrected cache-epoch experiment.
Each stdout retains ignored EGL teardown warnings. Raw successful outcomes are
present, but an independent exit-code/GPU-release file is absent from this pilot
mirror. That lifecycle limitation remains explicit.

Read-only server inventory found 188 `*subset-summary.json` files under the
authorized GeoReuse runs root, with no parse errors. Local inventory has 185.
Exactly four server summaries disable the cache: the two pilot runs above and
two earlier task-0/seed-7 smoke runs. All four summaries match local hashes and
metadata exactly. The three unmirrored summaries are cache-enabled records from
the historical host79 paired run; none fills the missing full-inference lane.
This inventory is bounded to this summary schema, not every possible log format.

Existing broader cache evidence stays separate:

- 30 September full LIBERO-Spatial report: official cache 30/30 across ten tasks
  and seeds 7,11,13; GeoReuse mask and KV variants each 27/30. No full-inference
  condition exists in that comparison. Mixed instrumentation prevents treating
  its timing as a final matched production result.
- Corrected cache-epoch production comparison: official and GeoReuse each 24/24
  episode records on tasks 0,1,2,9, seeds 7,11,13, with deterministic timing
  repeats. These repeats are not additional independent quality trials.
  Matched warmed-query overhead remains +2.39249 ms, not speedup.
- The 1710 decoder run, exact controls and registered residuals are closed in
  `stage1_decoder_decision_20261010.md`. They do not supply absent baseline trials.

## Remaining Acceptance Contract

Before a formal Stage 1 pass, fix and preserve the following independently of
new observed results:

1. Reference: exact model/checkpoint, faithful upstream revision/runtime and
   reported metric to reproduce. The pinned README specifies cache-on/off
   commands but no numerical result/tolerance. The original spec also leaves
   the tolerance unspecified; a same-runtime engineering comparison and
   published-result reproduction are distinct claims.
2. Coverage: all ten Spatial tasks for both baseline modes, with explicitly
   enumerated initial-state indices and enough per-task episodes for the chosen
   quality claim. Match settings and seed/state identities. Preserve faithful
   upstream; corrected cache-epoch is a separately named control.
3. Acceptance: predeclared quality margin/reference tolerance, uncertainty
   method and minimum coverage. Do not infer task parity from tiny all-success
   pilots or define the margin after seeing outcomes.
4. Timing: same physical GPU, matched production measurement scope and warmup
   rule, P50/P95/P99, paired denominators and failure accounting. Legacy printed
   episode averages are not equivalent to complete wall-clock query timing.
5. Execution: modern seven-host/immediate/UUID/foreign-PID guards, contained
   outputs and loaded-source pins, unique roots, exit/release evidence and
   expected duration under one hour and before the window deadline. Legacy
   pilot launchers are not safe to reuse unchanged under current constraints.

A bounded full-inference coverage run would add genuinely missing evidence, but
would not by itself certify a statistical or published-result tolerance. No
additional inference was launched merely to turn an undefined gate green.

## Verification And Durable Outputs

- `stage1_baseline_acceptance_audit.py`: standard-library analyzer, no model or
  renderer imports; fails closed on raw count/outcome/settings/path mismatches.
- Eight focused unittest cases pass locally and on the original remote runtime.
  Tests cover failures, duplicate/incomplete records, metadata mismatches,
  untouched inputs and allowed-path mapping.
- Initial audit JSON and initial format-check failures remain preserved.
  Final formatted audit and check records use separate validated filenames.
- Immutable original specification SHA-256 remains
  `3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.

No neural safety, quality parity, FLOPs reduction, novelty, broader Stage 1
completion or speedup is claimed. No production policy or pinned upstream was
changed. Next work is a predeclared baseline completion protocol, not another
capture of already completed decoder/frame/renderer evidence.

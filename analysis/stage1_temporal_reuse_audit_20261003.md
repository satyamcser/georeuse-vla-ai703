# Temporal Reuse Protocol Audit

Date: 3 October 2026, approximately 15:55 KST. CPU-only analysis of existing
artifacts and pinned source. No simulator, model, GPU job, or runtime change.

## Existing Evidence

The latest completed production comparison is
`stage1-paired-20261003-host80-gpu0-se3-finite-validation`: official and GeoReuse
each succeeded on 24/24 episode records, with warmed query means 211.40 and
214.45 ms and matched overhead +3.314 ms. There is still no end-to-end speedup.
The 24 records per condition contain deterministic timing repeats, not 24
independent quality trials. All existing results remain preserved.

Reusing its twelve case logs and the existing validated paired-report parser:

| Task | Official primary | GeoReuse primary | Official wrist | GeoReuse wrist |
|---|---:|---:|---:|---:|
| 0 | 31.33% | 30.66% | 33.20% | 30.82% |
| 1 | 32.58% | 32.03% | 32.78% | 31.72% |
| 2 | 32.21% | 30.32% | 34.10% | 29.72% |
| 9 | 32.40% | 29.51% | 33.80% | 32.14% |
| Unweighted episode mean | 32.13% | 30.63% | 33.47% | 31.10% |

Primary difference: -1.499 percentage points. Wrist difference: -2.371 points.
Each task has six records per condition: three seeds and two timing repeats.
These are means of printed episode mask percentages, including first queries
and warmups. They are not warmed-query counts, skipped-layer FLOPs, geometric
correspondence hit rates, or statistically independent quality evidence.
Raw episode values and aggregation are in `stage1_reuse_mask_audit_20261003.json`.

Counter definition in pinned source: `run_libero_eval.py:369-371` increments
the denominator once per model query and adds the returned task-static token
counts. At line 477 the suite summary divides those counts by query count and
256 patches. Each case runs one episode per task. `openvla_utils.py:852-853`
returns the length of the remaining primary/wrist static-token lists, conditional
on an active mask. The local task-selection wrapper can filter these lists before
returning them. This is a selected reuse-mask counter, not measured saved compute.

The current adapter begins with upstream pixel-static and attention-selected
candidates. Its smaller mask on this subset does not yet demonstrate recovery
of additional physically corresponding patches. It also does not establish that
mask shrinkage alone explains the measured overhead.

## Pinned Temporal-Image Bookkeeping Finding

Pinned source root:
`/rhome/satyam/projects/georeuse-vla/third_party/vla-cache_a4909880573868dee2769343d52e793c0341678b/src/openvla-oft`.

In `experiments/robot/libero/run_libero_eval.py`, `prepare_observation` returns
the same resized primary image as both `observation["full_image"]` and `img`.
`run_episode` appends current primary/wrist images to their replay lists before
assigning `prev_img = replay_images[-1]` and the corresponding wrist value.
It then sets `observation["prev_images"]` to those current images before calling
`get_action` with `last_caches` from the previous model query. The local wrapper
does not replace this rollout bookkeeping. The downstream action helper passes
current and previous images to static-patch selection when a prompt cache exists.

This is a source-level temporal bookkeeping defect relative to the intended
comparison against the image associated with the reused cache. Selecting the
previous *control step* instead would also not automatically fix the contract:
with an eight-action chunk, cache epochs are previous *model queries*.

To verify the control flow without importing the model or renderer,
`stage1_temporal_image_audit.py` extracts and executes the unmodified pinned
`run_episode` AST with a fake environment, observation preparation and action
helper. Images change at every control step, and eight-action chunks produce
three queries across twenty steps:

| Query | Current primary | Passed previous primary | Previous cache primary |
|---|---:|---:|---:|
| 0 | 0 | 0 | None |
| 1 | 8 | 8 | 0 |
| 2 | 16 | 16 | 8 |

Wrist IDs follow the same pattern with an offset of 100. All six passed
previous-image samples equal current images. All four samples with an existing
cache differ from its image epoch. The first query has no cache and is excluded
from mismatch counts. Local and server JSON agree except for the source path.
Three focused regression tests and lint passed, including a corrected fixture
that stores previous-query images. That fixture changes no production source.

Source snapshot: `artifacts/remote/pinned_run_libero_eval_temporal_audit_20261003.py`.
SHA-256: `b265b241a608138ce09a4426312fe6eb32a6327af2c1b45377677c6723ec1cf8`.
Raw audits: `stage1_temporal_image_audit_local_20261003.json` and
`stage1_temporal_image_audit_server_20261003.json`.

The stub audit proves argument bookkeeping. It does NOT measure actual simulator
or preprocessed model pixels, actual static-detector behavior, task quality,
latency, or the size of any resulting baseline bias. It is not itself a novel
GeoReuse method or a reason to discard prior measurements.

## Required Next Protocol

1. Preserve the faithful pinned upstream baseline and all existing runs. Label
   their protocol explicitly; do not silently rewrite results or upstream code.
2. In a separately named diagnostic, capture the actual model-input current image,
   passed previous image, and image attached to the reused cache epoch for both
   cameras. Record preprocessing, chunk/query IDs and cache resets. Keep mandatory
   fresh geometry sensor capture; the earlier raw-versus-refresh shortcut failed
   all 192 comparisons.
3. Add a separate corrected-temporal control only after those traces establish
   the intended contract. Store images when their query creates the cached state,
   not at each control step. Test resets, initial queries, chunks and both cameras.
4. Compare faithful and corrected controls with GeoReuse under matched source
   snapshots, tasks, seeds, physical GPU, quality and full-query latency scopes.
   Obtain a clean occupancy check and applicable user authorization before use.
5. Return to the original scientific question: measure geometry-recoverable reuse
   beyond the pixel-static candidate pool, evaluate cache boundaries and positional
   transport, and demonstrate a latency-quality Pareto improvement. CPU micro-
   optimizations and an upstream bookkeeping finding do not substitute for this.

No new full profile was launched after the 15:45 KST cutoff. The original full
research scope remains unchanged; positive wall-clock speedup remains outstanding.
Final server CPU regression passed 179 tests plus 53 subtests in 3.16 seconds,
with CUDA hidden, one CPU thread per library, offline operation and project-contained
temporary/cache paths. All eight production runtime hashes remained unchanged;
the recorded completed GPU runner PIDs were absent. Original specification hash
remains unchanged.

# Stage 1 Same-GPU Paired Timing Protocol

Status: prepared, synced, and CPU-tested (13 focused tests and clean lint).
The user approved the full paired batch and a separate short `.80` GPU-0 memory-fit
probe. Neither has launched because final occupancy checks found unsuitable windows.
Fresh occupancy checks remain mandatory; the actual CUDA wrapper is still untested.

## Question

Does the optimized GeoReuse runtime improve the latency-quality tradeoff against
official VLA-Cache when both are evaluated on the same physical GPU?

The isolated CPU benchmark shows that precomputing transport action counts saves
about 28 microseconds per 128-candidate geometry join on the local CPU. This is
too small to explain or resolve the millisecond-scale differences in the earlier
shared-server profiles. The scanning reference is a semantic ablation, not an
archived historical implementation. Avoid spending a long GPU run solely to
resolve this small count-cache effect.

## Conditions And Order

- Same OpenVLA-OFT checkpoint, environment, renderer, task IDs `0,1,2,9`, and seeds
  `7,11,13`; one trial per task in each invocation.
- Official condition: VLA-Cache enabled, GeoReuse mode `off`.
- GeoReuse condition: VLA-Cache enabled, mode
  `kv-transport-inline-filter-dynamic-wrist-risk`, KV start layer `2`.
- Twelve invocations, 48 episodes total: six invocations / 24 episodes per condition.
- Seed 7: official, GeoReuse, GeoReuse, official.
- Seed 11: GeoReuse, official, official, GeoReuse.
- Seed 13: official, GeoReuse, GeoReuse, official.
- One approved physical GPU for the entire batch, selected with `CUDA_VISIBLE_DEVICES`.
- Estimate: 35-45 minutes from the preceding 8m25s three-invocation profile;
  startup, shared-storage delays, or contention may extend it. Discuss launch with
  the user; any job expected to exceed one hour requires explicit permission.

## Measurements

- Preserve success, per-episode reported step time, and token reuse metrics for all
  48 episodes, including startup episodes.
- Add a CUDA-synchronized timer around the complete `get_action` call in both
  conditions, including GeoReuse geometry work and existing trace work. The extra
  query-record write occurs after the measured interval.
- Keep all query records. Predeclare warmed-query exclusions: first three queries
  in each process, and first two queries in each task. Exclusions affect only the
  warmed timing summary, never success accounting or raw artifacts.
- Report all-query timing separately from warmed timing. A query emits an action
  chunk; its latency is not the same unit as a single control-step latency.
- Compare matched task/seed episode means, with both repeats represented. Treat
  repeated deterministic trials as repeated timing measurements, not independent
  success samples. Report means, medians, tails, per-task differences, and variability.
- Keep GeoReuse's geometry/KV timing summaries. Do not label those instrumentation
  costs as model-only timing or infer final production latency from this probe.
- Record physical GPU, host, code hashes, visible-device setting, case order,
  resident GPU PIDs, free memory, utilization, CPU load, and process exit status.

## Scheduling

- Prefer an A6000 with no active compute occupants and sufficient CPU capacity.
- Require at least 37,000 MiB free and at most 5% utilization before launching each
  case, and a one-minute CPU load no greater than 75% of the logical core count.
  A changed GPU PID set, a busy device, or excessive CPU load defers subsequent cases.
- The runner records the initial resident PID set, but it cannot reserve the GPU
  or guarantee exclusivity. If unrelated work appears mid-case, preserve that
  fact and mark the affected timing as shared/contended; never signal its process.
- `.66` remains excluded while busy. Do not stop, kill, renice, or modify anyone
  else's work. Do not modify other projects, permissions, or account configuration.
- All remote files and runtime caches stay under
  `/rhome/satyam/projects/georeuse-vla`.

## Prepared Tools

- `--probe-dry-run` lists a separate eight-episode memory-fit probe without starting
  CUDA or writing outputs. `--probe-approved` runs official then GeoReuse at seed 7
  with the same four tasks/checkpoint, requiring 23,000 MiB free. It does not change
  the full paired mode's 37,000-MiB requirement or supply final comparison evidence.
- Both modes write post-evaluation allocator memory peaks and final device free
  memory outside timed action queries. Allocator peaks are not total-device peaks.
- `scripts/run_stage1_paired_profile.sh --dry-run` prints the exact case order
  without writing files or starting inference.
- `scripts/run_stage1_paired_profile.sh --approved` is the GPU launcher, after
  fresh inventory and the required discussion. A new run-family directory guards
  against duplicate launches and overwriting completed results.
- `baselines/vla_cache/run_libero_paired_profile.py` wraps the existing subset
  evaluator; it does not change inference or action selection logic.
- `tests/test_count_cache_reference.py` checks decision/count equivalence across
  collision, invalid-correspondence, empty-candidate, and disabled-transport cases; it also
  checks warmup labels and timing boundaries with a fake synchronization callback.

After completion, mirror the full run family locally, validate all 48 outcomes,
generate the paired comparison, verify the process exited, and update the working
specification and context. No result has been obtained from this prepared batch yet.

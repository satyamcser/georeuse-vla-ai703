# Real Per-Layer Cache Slot Provenance

3 October 2026, observation-only official VLA-Cache/cache-epoch diagnostic.
Run: `stage1-cache-slot-shadow-20261003-host81-gpu1-2036`, .81 GPU1.
Started20:36:26KST, ended20:37:17KST, exit0, duration51seconds.
Task0/seed7 succeeded1/1; this is a contract diagnostic, not independent quality trials.

## Validated Evidence

The opt-in observer recorded10 successful model queries,9 with an existing cache,
32 decoder layers and256 patches for each of two cameras. Both input RGB images
remained unchanged during all10 queries. Ten old-state reconstructions and320
actual decoder writes were observed; reconstruction calls were not counted as
fresh computation. No unknown visual-slot provenance was recorded.

| Measurement | Count |
|---|---:|
| Post-query visual slot/layer/query observations | 163840 |
| Computed in current query, age0 | 115902 |
| Reused from an earlier query, age>=1 | 47938 |
| Older than immediately previous query, age>1 | 32752 |
| Age>1 as fraction of reused observations | 68.32% |
| Maximum computation age | 9 model queries |

Age histogram0-9:115902,15186,9394,6156,4684,3694,3082,2404,1952,1386.
These are repeated observations across layers and queries, NOT unique physical
tokens, independent samples, FLOPs saved or a safe-reuse rate.

The analyzer checks query/reset order, camera/source epoch, exact retained metadata,
actual decoder-write destinations, layout lengths and absence of unobserved copies.
Six focused analyzer tests and the full contained CPU suite passed:
256tests+67subtests in5.00seconds; ruff passed. Final validated JSON:
`analysis/stage1_slot_age_real_validated_20261003.json`.
Earlier preliminary JSON is retained; it pins the earlier analyzer snapshot.

## Research Meaning

We now have actual model evidence that an individual KV slot can retain a state
computed before the previous model query. Geometry referencing only the previous
query's image therefore does not, by itself, address that slot's computation frame.
This supports the original source-provenance/cache-boundary investigation; it is
not novelty claimed from the upstream temporal bookkeeping issue.

Next join geometric source proposals to PRE-query per-layer provenance, using
the preceding recorded post-query state, not the current query's newly written
slots. Separately stratify previous-query, older and unknown sources. Numeric
boundary error versus fresh recomputation still needs a supported shadow reference.

## Limits and Safety

Known source age is not fresh conditioning, physical coherence, neural safety or
measured representation/action error. RGB frame references are not proved equal
to separately refreshed geometry RGB/depth/pose; forced sensor refresh remains.
GeoReuse copies were deliberately rejected by this first observer integration.
This single instrumented episode is not production latency or statistical quality.
The corrected production result remains+2.39249ms overhead, NOT speedup.

Fresh seven-host inventory and immediate occupancy guards passed; .66 was excluded.
All21 launch source hashes and four actual loaded-source pins were verified after
exit, before analysis changes. Runner2927433 exited; selected GPU1 was released:
15MiB used,24121MiB free,0% utilization,no compute applications at the check.
No other user's process was modified. All artifacts are mirrored under
`artifacts/remote/stage1-cache-slot-shadow-20261003-host81-gpu1-2036`.

# Geometry Proposals Joined to PRE-Query Slot Ages

CPU-only analysis of the SAME completed2036 official/cache-epoch episode.
No new GPU run, cache writes, policy change or expanded-pool intervention.

## Association and Pool

For geometry query q, read the cache ledger AFTER query q-1, which is the source
state BEFORE q. Never read q's post-query fresh writes as its source provenance.
Both camera streams and all32 layers are included. The existing rotation helper
maps raw geometry patch IDs to VLA patch IDs; BOS offset1 and wrist offset257
are preserved. Nine focused tests check prior-state selection, camera offsets,
rotation, unknowns, future ages, unsupported copies and malformed proposals.

All18 saved restricted geometry joins reproduce exactly through the existing
opportunity analyzer. The reported pool expands source candidates while excluding
recorded source and destination attention, preserving collision/filter ordering.
Partition proposal origins by membership in the recorded static/post-attention
source-index footprint. These partitions share the expanded collision pool:
they are NOT a comparison of separate restricted versus expanded policy runs.

## Results

| Proposal/layer/query observations | Primary | Wrist |
|---|---:|---:|
| Total in source-attention-excluded pool | 44032 | 13568 |
| Computation epoch matches previous query | 20334 | 8056 |
| Computation epoch older than previous query | 23698 | 5512 |
| Older-epoch fraction | 53.82% | 40.63% |
| Outside selected footprint: previous-query epoch | 10544 | 2822 |
| Outside selected footprint: older epoch | 1168 | 1690 |
| Older fraction outside selected footprint | 9.97% | 37.46% |

No unknown source observations occurred in this episode. Layers0/1 are included
for metadata diagnosis; these totals are not counts for a particular transport
start layer. Counts repeat proposals across layers and queries, NOT unique regions,
independent trials or estimated runtime reuse/FLOPs.

The wrist expanded footprint has both previous-query and older-epoch sources.
This motivates stratified neural-boundary measurements rather than assuming that
every geometrically matched origin is a fresh neural state. Older state is not
necessarily unsafe; some regions/conditioning may remain suitable. Conversely,
an equal query epoch does not prove fresh conditioning or physical coherence.

## Verification and Next Measurement

Final local/server JSON reports match exactly except run-root path, including
input/analyzer hashes. Nine focused tests passed; full contained CPU regression
265tests+67subtests passed5.56seconds,ruff passed. Saved results:
`analysis/stage1_geometry_slot_age_join_validated_20261003.json` and
`analysis/stage1_geometry_slot_age_join_server_20261003.json`.
Preliminary JSON remains intact with its earlier analyzer snapshot.

RGB source references still do not establish equality with separately refreshed
geometry RGB/depth/pose. Geometry validity and epoch compatibility are not neural
safety, representation/action error, quality or speedup evidence. No wrist-risk
fallback is applied to these diagnostic opportunity counts. GeoReuse transport
lineage remains unobserved by the official-only controller.

Next inspect supported pinned-model boundary hooks and build a tested, isolated
fresh-reference protocol. Capture numeric state errors with source age, actual
conditioning and position labels; preserve action/cache/config/RNG state and
separate instrumented diagnostics from production latency. The current corrected
production result remains+2.39249ms overhead; full research goals are unchanged.

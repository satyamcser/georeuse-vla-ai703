# Temporal Protocol Validation

Date:3October2026,approximately16:49KST. Original upstream files remain unchanged.
This is protocol validation, not a GeoReuse novelty or production speedup claim.

## Real Faithful Trace

Run `stage1-temporal-faithful-diagnostic-20261003-host81-gpu1-1635`:
official condition completed tasks0/1/2/9,seed7,one trial,4/4successes.
52queries include48cachedqueries and96camera comparisons. Every actual static
detector pair compared current with itself; every passed previous prepared image
differed from the previous query's cache-epoch image. All48actualBF16pixel tensors
changed relative to the previous query,shape(1,12,224,224).

The remaining GeoReuse condition was safely deferred,rootexit3. Its CPU load
snapshot was1.16; investigation showed nproc inheritedOMP_NUM_THREADS=1 and
reported one rather than36availablecores. That was an overly conservative
capacity calculation, not an overloaded host. The launcher now reads core count
with OMP thread-limit variables unset and retains the same75%actual-core limit.
A dedicated CPU regression test passes. No process was stopped or modified.

Earlier GPU0attempt1633 safely deferred before model loading due temporary compute
occupants. Both attempts and their unfavorable/partial outcomes remain mirrored.

## Corrected Cache-Epoch Trace

Separate run `stage1-temporal-corrected-diagnostic-20261003-host81-gpu1-1644`
completed with exit0 on the same physicalGPU1 after fresh seven-host inventory
and immediate occupancy guards. Both official and GeoReuse succeeded4/4.

| Condition | Queries | Cached queries | Camera samples | Current passed as previous | Previous differs from cache-epoch frame |
|---|---:|---:|---:|---:|---:|
| Faithful official | 52 | 48 | 96 | 96 | 96 |
| Corrected official | 51 | 47 | 94 | 0 | 0 |
| Corrected GeoReuse | 52 | 48 | 96 | 0 | 0 |

All190corrected cached camera samples match the previous-query prepared frame;
there are no same-image static comparisons among these samples. Actual model
pixel tensors changed on all47official and48GeoReuse cached queries. Trace
ordering, raw/prepared snapshots, model tensor provenance and cache object
identity were validated. Query-level cache epoch does not mean every reused
KV slot was freshly computed on that query; per-token cache age remains distinct.

Limited single-seed quality evidence only. Image-copy/hash work, tensor CPU
transfers and JSON writes are instrumented and included inside get_action;
these runs must not be used to claim production latency or statistical parity.
Episode mask percentages also include initial queries and warmups, not FLOPs.

Corrected source manifests record12hashes:9localruntime,2pinnedupstream andlauncher.
All12verified after exit;runner2359987absent,GPU1released15MiBused/24121free/0%,
host reports no compute occupants. Full CPU suite197tests+53subtests passed4.24s,
including temporal snapshots/resets/failures/BF16/partialreports/capacity regression.

Raw traces and reports:
`analysis/stage1_temporal_faithful_real_trace_20261003.md/json`,
`analysis/stage1_temporal_corrected_real_trace_20261003.md/json`,
and corresponding complete/partial mirrors in `artifacts/remote/`.

## Next Experiment

Run explicit `cache-epoch` production official-versus-GeoReuse conditions on one
freshly checked GPU,with temporal/geometry/KVdiagnostic traces off. Use balanced
seed7/11/13condition ordering,tasks0/1/2/9,one trial,two timing repeats per seed,
new root,full synchronized get_action timing,quality,masks,source provenance.
Preserve negative outcomes. Keep these separate from faithful-upstream profiles;
cross-protocol differences are not isolated causal ablations.

Afterward, return to geometry-recoverable reuse beyond the pixel-static candidate
pool and measured cache boundaries. Correcting this baseline protocol does not
replace the original full scientific contribution or guarantee speedup.

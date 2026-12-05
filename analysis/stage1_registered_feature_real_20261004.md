# Registered Patch-Center Feature Discrepancies

## Scope

CPU-only analysis of EXISTING1528jointcapture; no model forward, simulator
sampling, GPUlaunch, policy change or threshold tuning. Predeclared protocol:
`analysis/stage1_registered_feature_protocol_20261004.md`. Actual original
MODEL QUERY q-1/q frames, sampled poses/depth and already-computed fresh
pre-decoder vision/projector tensors are compared, not refreshedgeometryRGB.

Both cameras9adjacentquerypairs x256sourcepatch centers =4608repeated physical
patch-pair observations; each is evaluated at two feature boundaries, giving
9216representation-pair rows. They are not unique tokens or independent trials.
Source feature age1MODELquery; original-aged per-layer decoder KV is NOT tested.

Fixed3cm absolute depth consistency is the existing LiberoCameraMotion
configuration default. Geometry assumes a stationary world point; nearestdepth/
nearestpatch assignment is an approximation to a transformer receptive field.
Collision rejection uses the existing transport planner; no tensors are copied.

## Validated Results

| Camera / Boundary | Matched / Source | Cosine Distance Control -> Mapped | Relative L2 Control -> Mapped |
| --- | --- | --- | --- |
| Primary / Vision | 2056 / 2304 | 0.125635 -> 0.125635 | 0.440628 -> 0.440628 |
| Primary / Projected | 2056 / 2304 | 0.120565 -> 0.120565 | 0.438475 -> 0.438475 |
| Wrist / Vision | 962 / 2304 | 0.499830 -> 0.334387 | 0.983116 -> 0.798285 |
| Wrist / Projected | 962 / 2304 | 0.496161 -> 0.345755 | 1.000702 -> 0.827466 |

Matched controls use exactly the same collision-free target set. Mappedfeature
uses previous[source_i] vs current[target_j]; same-indexcontrol uses
previous[target_j] vs current[target_j]. No pair is retained because its error
is favorable. Primary mappings never change patch ID, hence no improvement.

Wrist962matchedpairs include946moved/16same-index. RelativeL2 improves/worsens/
ties741/205/16atvision and726/220/16atprojected. Cosine improves/worsens/ties
738/208/16and720/226/16respectively. Absolute discrepancies remain substantial.
Projected mappedrelativeL2 p95=1.224742/max2.289869;controlp95=1.452378/max2.261439.
MappedvisionrelativeL2 max2.259530 exceeds controlmax1.570833 despite lowermean.
ALLnegative/adverse cases andper-query groups are retained in JSON.

## Exclusions And Source Footprints

Primary2304:2056depth-consistent,155behindobserved,93frontofobserved.
Wrist2304:962depth-consistent collision-free,634outside targetmodelcrop,
105behindcamera,271behindobservedsurface,52frontofobservedsurface,
280many-to-one collision exclusions. Counts sum tosource denominator exactly.
Depth consistency is NOT physical visibility or dynamic-object identity proof.

Wristprojected sourcepool labels, without changing the correspondence filter:

| Source Footprint | Matched / Source | Moved | Relative L2 Control -> Mapped | Better / Worse / Equal |
| --- | --- | --- | --- | --- |
| Official remaining | 395 / 989 | 395 | 0.948175 -> 0.793546 | 282 / 113 / 0 |
| Nonstatic, source-attention excluded | 169 / 415 | 167 | 0.968412 -> 0.845036 | 120 / 47 / 2 |
| Recorded source-attention footprint | 398 / 900 | 384 | 1.066544 -> 0.853669 | 324 / 60 / 14 |

The169nonstatic observations are numerical examples outside the remainingpool,
not supported additional runtime reuse. The398attention-source observations
remain separately labeled, NOT conservative-policy eligible. Targetattention,
wrist-risk fallback, original slot age and neural safety are not inferred from
these source-footprint annotations. No expanded-pool intervention/evaltuning.

## Verification

- Tenactual predict pixel tensors exactly match captured vision inputs by
  dtype/shape/rawbyteSHA. Temporal cache epochs and modelimage bindings pass.
- All18actualstatic/attention call records reproduce remaining sourcefootprints,
  camera order/global offsets/counts. Native modelpatch IDs are NOT rotatedagain.
- 20same-query registration controls x256patches =5120identity pairs; both feature
  boundaries have exactzero componentRMSE/relativeL2,cosine within1e-12roundoff.
- Matchedtarget query/patch IDs are unique, denominators/statuses conserve,
  allper-pair deltas reproduce summaries. Undefinedzero-norm metrics remainunknown.
- 16focusedtests6.52s andFULL481tests+67subtests26.16s passed,ruff/formatpassed.
  CUDAhidden/thread1/offline/containedtmp/cache. No productionruntime change.
- All19actually-loaded sourcepins and saved1453renderer raycontracts verified
  again byCPUanalyzer. Supplementary postcapture installedtimm PatchEmbed source
  pin83f7355d... andcapturedPrismatic camera-concatenation source ground layout;
  supplementary sourceinspection is NOT retroactive runtime dispatch evidence.

AnalyzerSHA `ca0509a49f92f79f79006252ab71e7a9cf08151b9b65850f5dd0fd2067dd2efc`.
ProtocolSHA `2eafb619cb604f30be3eb0797497a051938841471f1b31ccda4b69d89948d5a0`.
ValidatedJSONSHA `4aee9bf9450d91fd2ef6b8532770563fb784a18b782a79dcdc19358ba157967c`.
FULLXMLSHA `dec1f9d7c62fe414dd33d91a7f7d6287090fd579533da4560197121a80d7c9f1`.
PreliminaryJSON/allfocusedXML preserved. Local/server hashes match;allmirrored.
Original immutable specification SHA remains3523392f... unchanged.

## Gate Decision

Numerical STATIC-WORLD registeredpatch-center vision/projector discrepancies
are now measured with original-frame compatibility and explicit exclusions.
This does NOT measure aged cached-state transport error, freshdecoder/KV error,
action error, quality parity, FLOPs or speedup. Fulltask landmark/ray residuals,
exact patchfootprints and visibility/dynamic alignment remain unproved.

Do NOT enable expanded-pool reuse or tune policies from this episode. Next
inspect exact supported pinned decoder/cache boundaries and implement isolated
fresh-reference CPU noninterference contracts: independentcache storage,
originalactions/cache/config/RNG/counters preserved, actualpositions/conditioning
explicit. Separate full-fresh from cache-conditioned references; unsupported
replays failclosed. Any later distinctshadow inference needs testedcontracts,
fresh7hostinventory/guards/loadedpins/timefit. No repeated1528/oldercaptures.

Historical0555metricunknowns remain unchanged. No active own GPUjob/test/session.
Latestproduction paired overhead remains+2.39249ms, NOT speedup. Stage1 andfull
research are not complete. Windowends19:38:33KST withnoimplicitrenewal.

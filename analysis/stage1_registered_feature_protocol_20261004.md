# Registered Model-Query Feature Protocol

Declared4October2026 before computing1528feature discrepancies. CPU-only,
existing evidence; no inference, policy intervention or evaluation-set tuning.

## References

Use adjacent MODEL QUERIES q-1 andq within the same episode, both cameras.
Features are actual already-computed fresh vision/projector outputs BEFORE
decoder/cache conditioning. Source feature age is exactly1modelquery; these
are NOT original-aged decoder KV slots, and no freshdecoder reference exists.
Use EACH model input's witnessed ORIGINAL sensor pose/normalizeddepth and
sample-time conversion coefficients. Do NOT substitute mandatoryfreshgeometry
arrays/poses or crossrun2111poses.1528same-query binding/tensor hashes and1453
toy renderer ray contract must pass before analysis.

## Correspondence

Native model row-major16x16patch centers in224x224integer-center sample domain:
((column+.5)*14-.5,(row+.5)*14-.5). Camera order primary thenwrist; two fused
backbones concatenate channels within each camera, cameras concatenate tokens.
Ground layout in captured model source and supplementary installed timm
PatchEmbed flatten(2).transpose(1,2) source inspection; latter is NOT a new
retroactive runtime method witness.

Use tested croparea0.9/180rotation/half-pixel resize plus measured rawOpenGL to
CVcorner bridge. Sample original metricdepth at raw coordinate floor(x+.5),
without interpolation or border clamping. Backproject source center as a point,
assume its world position is fixed, reproject into target ORIGINAL sampledcamera,
and assign half-open model patch membership. This approximates a patch footprint,
not its context-rich transformer receptive field or actual object motion.

Report source-invalid, behindcamera, outside-target-model, invalidtargetdepth,
behindobservedsurface, frontofobservedsurface and depth-consistent counts.
Absolute depth-consistency tolerance0.03m is the EXISTING LiberoCorrespondence
configuration default, declared unchanged before results. Bothsigned mismatch
tails preserved. Depth agreement is not proof of visibility or dynamic alignment.
Use existing build_georeuse_transport_plan(drop_target_collisions=True) to reject
ALLmany-to-one depth-consistent assignments. No expanded-pool intervention.

## Metrics And Controls

For every projected pair, report cosine distance1-cosine and relativeL2
norm(source-target)/norm(target), plus rawcomponentRMSE. Undefined zero-norm
cosine/relativeL2 is unknown, not zero. Retain per-pair source/target IDs,
depth residual, pixel shift, filter/exclusion reason and all unfavorable errors.

Primary matched comparison uses collision-free depth-consistent pairs. Geometry
uses previousfeature[source_i] versuscurrentfeature[target_j]. Same-indexcontrol
uses previousfeature[target_j] versuscurrentfeature[target_j], on EXACTLYthe
same target set. Retain signed geometry-minus-control errors and counts better/
worse/equal, split moved/same-index andcamera/query. Do not select better pairs.
Self-query identity projection andfeaturecomparison is the zero-error CPUcontrol.

Annotate officialpost-attention SOURCE-footprint membership using model-native
patch IDs and actual cached-query selection ordering. Outside remainingpool is
split into sourceattentionexcluded versus nonstatic footprint. This is metadata,
not supported action/cache reuse or a fresh neural selection decision. Pool
partitions do not change correspondence/collision policy or error denominators.

## Gates

Outputs are registered STATIC-WORLD patch-center feature discrepancies with
explicit depth/collision exclusions, not neural transport/KV boundary errors,
safety, quality parity, FLOPs or speedup. RefreshedgeometryRGB features and deeper
freshreferences remain unavailable. Camera/epoch/layout failures stop analysis;
no speculative repair, rerun or threshold tuning. Report exact denominators as
repeated patch-pair observations, not unique tokens or runtime reuse counts.

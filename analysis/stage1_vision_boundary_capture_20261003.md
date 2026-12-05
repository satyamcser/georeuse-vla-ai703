# Fresh Vision/Projection Boundary Capture

Official/cache-epoch task0/seed7 observation-only diagnostic on .81GPU1:
`stage1-vision-projector-shadow-20261003-host81-gpu1-2111`.
Started21:10:01KST, ended21:10:54KST,53seconds,exit0,task success1/1.

## Captured References

Ten queries contain private CPU snapshots of the already-computed model outputs:

| Boundary | Actual shape | Dtype |
|---|---|---|
| Model input pixels | 1x12x224x224 | BF16 |
| Fused vision features | 1x512x2176 | BF16 |
| Projected visual embeddings | 1x512x4096 | BF16 |

No extra model forward, teacher query or cache replay occurred. Forward hooks return
None and leave original arguments/outputs unchanged; snapshots detach/copy onto
private CPU storage. Hooks operate only inside explicit action-query scopes and
are removed on close. Full disabled behavior remains unchanged; flags are opt-in.
The production report parser rejects boundary-instrumented timings.

All10 tensor-file hashes verified. All10 input-RGB and action hashes match the
preceding2036 official/cache-epoch diagnostic exactly. This supports noninterference
on this deterministic episode, NOT statistical quality parity or broad determinism.
Raw tensors and complete metadata are mirrored under `artifacts/remote/<runname>`;
mirror size117759374bytes. Partial/error captures are retained by the collector.

All23 launcher-source hashes and9 actual loaded-source pins verified after exit,
before further runtime changes. Runner3010866 and SSHsession93294 exited; mirror
session5243 completed. GPU1 released15MiBused/24121MiBfree/0%,no compute apps at
the check. Fresh seven-host inventory/idle guards passed; .66 excluded, other
users' processes untouched, no training. Inventory:
`analysis/stage1_boundary_inventory_20261003_2110.txt`.

## Pixel Registration Finding

Pinned `prepare_images_for_vla` applies `center_crop_image` with0.9 area before
model preprocessing when `center_crop=true`, as in this run. Existing geometry
uses a full camera TokenGrid and a180-degree patch-ID rotation; it does not encode
the center crop. Numeric feature comparisons indexed by that legacy mapping would
not yet be physically registered geometry-boundary error measurements.

CPU execution of the UNCHANGED isolated upstream `crop_and_resize` on a coordinate
ramp confirms axis scale sqrt(0.9)=0.9486833. Crop-area1 identity control error0;
affine sampling error1.10e-5pixels. In the224-input domain, means over14x14patches
shift up to5.3883pixels per axis compared with full-grid patch means. This is not
a simulator RGB or model-feature error; raw256 resize/JPEG/interpolation, flip,
image-processor transforms and pixel-center conventions still need registration.

Raw report `analysis/stage1_image_crop_contract_cpu_20261003.json` pins the actual
source and isolated function AST. Two focused tests passed; full contained CPU
regression278tests+67subtests passed12.11seconds. Ruff,compile,shellsyntax and
launcher dry-run passed. No production camera/grid/policy change was made.

## Next Work and Limits

Inspect actual loaded image-processor transforms and add tested explicit
camera-to-model pixel registration with inverse maps and calibration conventions.
Preserve historical raw-grid results under their original labels; do not silently
replace the faithful baseline or tune on the evaluation episode. Then associate
fresh vision/projector source-target references with registered regions and source
epochs before interpreting numeric boundary errors. Deeper cache-conditioned KV,
position rebasing, action error and closed-loop quality remain separate measurements.

These captures are fresh PRE-decoder features, not fresh full-decoder KV references.
No boundary error, neural-safe reuse, FLOPs reduction, novelty or speedup is claimed
from this trace or the crop finding. Corrected production overhead remains2.39249ms.
Original full research scope is unchanged; the immutable source SHA was reverified.

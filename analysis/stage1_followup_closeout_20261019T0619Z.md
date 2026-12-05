# GeoReuse Stage 1 Follow-up Closeout

Checked at: `2026-10-19T06:19:32Z`  
Status: **NOT CERTIFIED**

The fresh private checkpoint copy passed its pre-launch integrity audit: 268 source files, 25 private files, exact byte totals, regular files, link count one, distinct source inodes, and unchanged source hashes. One real initialization-only GPU witness then initialized the private policy on host `.68`, physical RTX 3090 GPU 0. It made one initialization call, completed all six required loader calls, made zero inference calls and zero `get_action` calls, and released the GPU. The evidence was rejected fail-closed.

## Blocking evidence

- The live runtime contained 41 source pins versus the independently declared 37. The exact four additional sources were `contextlib.py`, `torch/autograd/grad_mode.py`, `torch/utils/_contextlib.py`, and `transformers/utils/deprecation.py`. The full diagnostic is mirrored in `artifacts/remote/stage1-actual-policy-gpu-init-20261019T0652Z/stage1-actual-policy-gpu-init-20261019T0652Z/runtime_source_difference.json`.
- The live model class was the intentional post-loader generated subclass with direct bases `OpenVLAForActionPrediction` and `GenerationMixin`; its exported-class identity did not match the loader-returned class. This is evidence that the generated class structure must be represented explicitly, not a basis for silently accepting the mismatch.
- Initialization added the upstream file `config.json.back.20261019_151803` to the private copy. It was mirrored locally with SHA-256 `bcb688a66f3e94a42311b77d37b7e1484886701f7b2aa8e36d165dfccac92ae6`. The copy is preserved and permanently non-reusable; no repair or deletion was performed.

## Gate ledger

- Gate 1, actual Python source/config: **FAIL**. The exact runtime source set and generated model identity did not match the pinned declaration.
- Gate 2, private bytes/installation/consumption: **UNKNOWN**. Six loader calls completed, but the accepted association proof was not reached after the runtime rejection.
- Gate 3, processor/tokenizer/native/backend: **UNKNOWN**.
- Gate 4, noninterference/ownership: **UNKNOWN**. Cleanup and release were verified, but the complete accepted state proof was not reached.
- Gate 5, real CLI file effects: **FAIL**. The upstream backup write changed private membership.
- Gate 6, staging duration/capacity: **UNKNOWN**.
- Gate 7, GPU exit and evidence handling: **PASS**. Runner return code was 1, launcher exit was recorded, and GPU release was verified with 24,086 MiB free and no compute PIDs after exit.
- Gate 8, matched validation protocol: **UNKNOWN / INADMISSIBLE**. Prerequisite gates are not all positive, and the authoritative acceptance/statistical contract is absent.

## Denominators

- Fresh private copy: planned 1, attempted 1, completed 1, reusable 0.
- Initialization-only witness: planned 1, attempted 1, returned 1, accepted 0.
- Required loader files: planned 6, attempted 6, completed 6, accepted 0.
- Inference: planned 0, attempted 0, completed 0.
- `get_action`: planned 0, attempted 0, completed 0.
- Matched full-inference validation: admissible 0, attempted 0, completed 0.

## Exact owned job

Run root: `/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-gpu-init-20261019T0652Z`  
Host: `143.248.201.68`, physical GPU 0, UUID `GPU-248ba6e0-7e5a-413b-d9a8-48ab3f5d3554`  
Runner PID: `2905374`; runner return code: `1`; GPU released: **yes**; no owned job remains active.

No matched full inference, GeoReuse intervention, training, evaluation tuning, or formal certification was performed. The remaining work is the narrow source/class reconciliation and, only after that, a new isolated witness with a new copy. This pass does not certify Stage 1.

# GeoReuse Stage 1 Follow-up Closeout

Checked at: `2026-10-19T06:40:00Z`  
Status: **NOT CERTIFIED**

The corrected v5 runtime reference was independently hash-pinned and bound to a new private checkpoint copy. The copy passed its pre-launch integrity audit: 268 source files, 25 private files, exact byte totals, regular files, link count one, distinct source inodes, and unchanged source hashes.

One and only one corrected initialization-only GPU witness was run on host `.68`, physical RTX 3090 GPU 0. It initialized the private policy, returned the five-component tuple, completed all six required loader calls, made zero inference calls and zero `get_action` calls, and released the GPU. The witness failed closed with return code 1 and was not accepted.

## Blocking evidence

- The corrected 41-source runtime set matched the pinned runtime reference exactly. The full composition still observed one additional callable source, `analysis/stage1_baseline_timing_report.py`, SHA-256 `8fe470a0c47f02024f655bec83a2cf6745021a2a8198fce57b9edd62ee302740`, which was absent from the declared 53-source composition. The exact failure was `ValueError: Actual full-policy composition source set differs`.
- The pinned Transformers factory source remains SHA-256 `c017394b364a5750b1c91dd1ce8712f55af89021c2a8cd17053aad8698e781bd`. It constructs the post-loader class with direct bases `(model_class, GenerationMixin)`. The live generated class had those exact two direct bases, but its identity was distinct from the dynamic loader-returned class. This remains a narrow fail-closed binding requirement, not an acceptance condition.
- Initialization added the upstream file `config.json.back.20261019_153741` to the private copy. Its SHA-256 is `bcb688a66f3e94a42311b77d37b7e1484886701f7b2aa8e36d165dfccac92ae6`. The copy is preserved and permanently non-reusable; no repair or deletion was performed.

## Gate ledger

- Gate 1, actual Python source/config: **FAIL**. The runtime subset matched, but the complete composition and generated-class identity did not satisfy the pinned acceptance declaration.
- Gate 2, private bytes/installation/consumption: **FAIL**. Six loader calls completed, but the accepted association proof was not reached after the composition rejection.
- Gate 3, processor/tokenizer/native/backend: **UNKNOWN**. The witness reached component observations but did not produce accepted complete evidence.
- Gate 4, noninterference/ownership: **UNKNOWN**. Cleanup and GPU release were verified, but the complete accepted state proof was not reached.
- Gate 5, real CLI file effects: **FAIL**. The upstream backup write changed private membership.
- Gate 6, staging duration/capacity: **UNKNOWN**.
- Gate 7, GPU exit and evidence handling: **PASS**. Runner exit, no post-exit compute PIDs, and unchanged 24,086 MiB free memory were recorded and mirrored.
- Gate 8, matched validation protocol: **UNKNOWN / INADMISSIBLE**. Prerequisite gates are not all positive, and the authoritative acceptance/statistical contract is absent.

## Denominators

- Fresh private copy: planned 1, attempted 1, completed 1, reusable 0.
- Initialization-only witness: planned 1, attempted 1, returned 1, accepted 0.
- Required loader files: planned 6, attempted 6, completed 6, accepted 0.
- Inference: planned 0, attempted 0, completed 0.
- `get_action`: planned 0, attempted 0, completed 0.
- Matched full-inference validation: admissible 0, attempted 0, completed 0.

## Exact owned job

Run root: `/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-gpu-init-20261019T0640Z`  
Host: `143.248.201.68`, physical GPU 0, UUID `GPU-248ba6e0-7e5a-413b-d9a8-48ab3f5d3554`  
Runner PID: `2922864`; runner return code: `1`; GPU released: **yes**; no owned job remains active.

Mirrored run artifacts:

- `witness.json`: `0df702ba78c11cb98f30243e3cad7dbb97cd11e5c016115d9d2b1323a9b1fb3e`
- `launch_status.json`: `180e17feef59311050c87f4b8768937bb4367544d75406fd0f0f72eb92b8a89f`
- `class_export_diagnostic.json`: `6d59426cd426fd3350f197dbb1a77f4d9d7df7b49916fab90a04c13b413cb284`
- `runner_stderr.txt`: `b2d8f46d8d16682a9c9d65a77377d2df0d8c0cb88cf2f7827a9d8ae45c6d9320`
- `runner_stdout.txt`: `86146731e2abd30250b97db08a4fdbbdcb8bab7cfd1330b3a663e3eaf184c703`

No matched full inference, GeoReuse intervention, training, evaluation tuning, or formal certification was performed. Stage 1 remains **NOT CERTIFIED**. The remaining work is the narrow callable-source reconciliation and generated-class representation, followed by a fresh-copy witness only under a separately authorized future window.

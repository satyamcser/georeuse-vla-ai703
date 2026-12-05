# GeoReuse Stage 1 Final Closeout

Checked at: `2026-10-19T09:03:00Z`  
Window deadline: `2026-10-19T09:21:42Z`  
Status: **NOT CERTIFIED**

No new owned job was active at closeout. The latest preserved ledger and evidence were re-read and their recorded hashes remain unchanged. No second GPU witness, matched full-inference validation, training, evaluation tuning, or policy repair was run.

## Gate ledger

- Gate 1, actual Python source/config: **FAIL**. The corrected 41-source runtime subset matches its pinned reference, but the complete composition still observes the undeclared `analysis/stage1_baseline_timing_report.py` callable source; the generated model class is also distinct from the loader-returned class identity.
- Gate 2, private bytes/installation/consumption: **FAIL**. Six loader calls completed, but accepted installed-state/composite-consumption evidence was not reached.
- Gate 3, processor/tokenizer/native/backend: **UNKNOWN**.
- Gate 4, noninterference/ownership: **UNKNOWN**.
- Gate 5, real CLI file effects: **FAIL**. Initialization preserved the upstream-added `config.json.back.20261019_153741`; that private copy is non-reusable.
- Gate 6, staging capacity/duration: **UNKNOWN**.
- Gate 7, GPU exit/mirror: **PASS** for the one completed witness. The runner exited and GPU release was verified; no owned PID remains.
- Gate 8, matched validation protocol: **UNKNOWN / INADMISSIBLE**.

## Denominators

- Fresh private copy: planned 1, attempted 1, completed 1, reusable 0.
- Initialization-only witness: planned 1, attempted 1, returned 1, accepted 0.
- Required loader files: planned 6, attempted 6, completed 6, accepted 0.
- Inference: planned 0, attempted 0, completed 0.
- `get_action`: planned 0, attempted 0, completed 0.
- Matched full inference: admissible 0, attempted 0, completed 0.

## Exact owned job and evidence

- Run root: `/rhome/satyam/projects/georeuse-vla/runs/stage1-actual-policy-gpu-init-20261019T0640Z`
- Host/GPU: `143.248.201.68`, physical GPU 0, UUID `GPU-248ba6e0-7e5a-413b-d9a8-48ab3f5d3554`
- Runner PID: `2922864`, return code `1`, release verified, active owned jobs: none.
- Gate ledger SHA-256: `0026ffccdd4a82fd73d57caf2912300883b2b1b17fc3cd77151f523895c07793`
- Witness SHA-256: `0df702ba78c11cb98f30243e3cad7dbb97cd11e5c016115d9d2b1323a9b1fb3e`
- Private-copy integrity SHA-256: `2ad7b919b5a7bc9963f6ac8ef6fdf96f7f739d2edc0a87640d9ca2b3c63332b9`
- CPU regression record SHA-256: `f90fd8a86b427bf5e09168dd876176ef775f27b3b33164ffc566630a262b0f0a`

The authoritative checkpoint, coverage, quality/timing aggregation, tolerance, and statistical acceptance contract remains absent. Engineering evidence is preserved, but Stage 1 is **NOT CERTIFIED**.

The final closeout was hashchecked locally. A remote mirror attempt to the permitted project host `.68` ended with a lost connection, so no remote mirror is claimed for this new closeout.

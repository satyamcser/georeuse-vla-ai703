# GeoReuse live CPU import audit, 1 December 2026

The assembled comparison book contains 66 class declarations, 18
endpoints and 201 pinned sources. The independently archived model
source and runtime manifest bind both VisionTransformer forwards and
all 48 LayerScale forward registrations. The selected layers are
22 and 25 for the 24-block and 27-block branches. The assembly checks
the input hashes, layer ownership and contained relocation of the
dynamic model package. The 203 focused CPU regressions passed.

The first import audit on `143.248.201.80` reached all 66 class exports,
18 endpoints and 606 method origins. It rejected nine method origins
that the initial AST projection missed. Torch assigns `Module.forward`
and `Module.__call__` from other functions. Transformers copies four
inherited `push_to_hub` functions, and three `PreTrainedModel` methods
use `functools.wraps`. The corrected assembly checks those assignments
and decorator targets directly in the independently hash-matched
sources. It preserves the original diagnostic.

The corrected audit matched all 606 method origins and all 18 endpoint
origins before the full verifier found 65 undeclared Python dependencies.
The exact hashes of 63 files matched installed wheel RECORD or Conda
package metadata. The project checkpoint helper matched its prior
initialization reference, and upstream `train_utils.py` matched the
blob in commit `a4909880573868dee2769343d52e793c0341678b`. The new
source closure incorporates only those 65 matched hashes.

The final contained CPU import audit passed. It matched 66 class
exports, 18 endpoint exports and 606 method origins. The full Python
witness compiled and checked 124 loaded source files and performed
two successful validation reads. No model object was constructed and
no inference ran. Both the import book and its mirrored result are
scoped to the pre-initialize reference.

| Local file | SHA-256 |
| --- | --- |
| `analysis/stage1_matched_python_book.py` | `e70f49fdda6b1c5c193dfa22870a6984ffba61231c36787006bbca5d20954205` |
| `analysis/stage1_matched_python_import_audit.py` | `5bd0ddd091a3371788a9352649c2a3685cf20b19c47bce338fe1fffe8fbb9ed1` |
| `analysis/stage1_matched_python_book_20261201T1835Z.json` | `02ffff8abfea119518db269464dddc97900673c31224c3f53024962c952a5740` |
| `analysis/stage1_matched_python_book_20261201T1839Z.json` | `9ba0097ca4ce417ba82a901d7300622932186a15a257ef9d9cf57bf8aa0447eb` |
| `analysis/stage1_matched_python_book_20261201T1844Z.json` | `efeceab6123815cefcc938b14edcee2d065e2da9a630bb55e4613d4a54e18305` |
| `analysis/stage1_matched_python_source_provenance_20261201T1844Z.json` | `5a4f48152439d0c71be22b1f027bd626a78c51b0d7ecf16467a2b3f68a1ad9e2` |
| `analysis/stage1_matched_python_source_closure_20261201T1844Z.json` | `f9cca0e11061d4889feb2a1be638bfc4e957a614fc0bba62f4d3d7e6d89c26ac` |

## Run records

- First CPU import audit used
  `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1836Z`.
  Supervisor PID `1882733` and Python PID `1882734` exited, and status
  was 2. CUDA was hidden, Torch CUDA was uninitialized and zero models
  were constructed. Five evidence files matched SHA-256 on the host
  and in the local mirror. Manifest SHA-256
  `8eff85736ff914075b5c492ed2618b6b05fbd14b7bb4af832e2cccc0cf5575ab`.
- Corrected CPU import audit used
  `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1840Z`.
  Supervisor PID `1884100` and Python PID `1884101` exited with status 2
  at the undeclared source checks. CUDA was hidden, Torch CUDA was
  uninitialized and zero models were constructed. Seven evidence files
  matched SHA-256 on the host and in the mirror. Manifest SHA-256
  `a7eaff368d3cd830931531bb2b4b9225ec15d46b20f79befebc286ba1509374d`.
- Final CPU import audit used
  `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1844Z`.
  Supervisor PID `1885801` and Python PID `1885802` exited with status 0.
  Its book digest is
  `9314455decca7938becf5c785ac0f4bb1bf6eadfb4575c89947c7df8714b5d2c`.
  CUDA was hidden and Torch CUDA was uninitialized. Seven files matched
  SHA-256 on the host and in the mirror. Manifest SHA-256
  `dcde9832507b3484e2a80e9ff38f539f26fda9baac1e4b956e550a4a88d57b91`.
  Result SHA-256 `c435d76c03ec17b72ee50995517d19ffa5a50dc19decbcadc6eca7e8e76a144e`.

The earlier preparation PID `1767590` and initialization launcher and
runner PIDs `1770788` and `1770800` were absent at the initial .80
check. Their roots remain
`/rhome/satyam/projects/georeuse-vla/runs/stage1-private-preparation-20261201T1212Z`
and
`/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z`.
The earlier witness verifies exit and GPU release. Its initialized
checkpoint copy remains spent. All new remote writes were isolated in
the three CPU run roots. No owned process remains active.

## Remaining live readiness

Wire the passing Python book to the dated guarded case runner and
supervisor. Rebind exact dynamic and project source paths for each
fresh run and check the book before initialization and after cleanup.
The observed instance registrations, timed-query noninterference,
staging capacity and full duration, and the frozen run protocol still
need evidence. The gate ledger remains **5 PASS and 3 UNKNOWN**.
Matched live attempts and completions are zero. Stage 1 remains
uncertified, and the latest measured result is still **+2.39 ms/query**
versus official VLA-Cache with **24/24 successes per arm**.

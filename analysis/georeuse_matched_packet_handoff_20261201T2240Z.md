# GeoReuse matched comparison draft, 1 December 2026

The local draft and its remote copy on `143.248.201.80` match across all 38 payload files. The remote packet is `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-draft-20261201T2240Z-packet` and has 7,126,061 bytes of file content. The draft sets `gpu_launch_authorized` to false. The plan covers one paired engineering case across three sequential conditions, full inference, faithful VLA-Cache and optimized GeoReuse. It binds LIBERO-Spatial task 0, initial state 0 and seed 7 to the archived checkpoint and inputs. The current draft has zero attempted and zero completed matched cases.

The separate read-only audit on `.80` matched 211 of 211 existing pins, including the 16 files staged in the packet overlay, the initial state, the BDDL task, and the LIBERO config seed. The three dynamic model files for each condition remain pinned for verification after creation in its own cache. The run-owned overlay isolates the changed runner files from the shared repository. The earlier source snapshot identified ten missing sources and seven mismatches. Of those seventeen paths, sixteen runner sources are now staged in the overlay. The archived manifest validation tool remains in the historical evidence. The matched runner does not import it, and its Python witness checks the sources it actually loads. The first transfer under `stage1-comparison-draft-20261201T2238Z-packet` failed checksum verification because its manifest listed itself. The failed packet was preserved. The draft builder now emits a checksum manifest over the payload files, and the corrected separate transfer passed.

The worker and supervisor verify case settings and the bound, independently audited private checkpoint before model loading. The worker reports the peak PyTorch CUDA allocated and reserved memory for its lifetime on the selected device, including initialization. The supervisor carries these values through the evidence mirror and receipt. This metric has CPU fixture coverage and awaits a live measurement. The focused CPU regression suites passed 213 tests, including 26 matched-path tests. The final matched-path rerun under the base interpreter returned one import error because it lacked NumPy. All 26 tests then passed under the existing `torch-gpu` environment with CUDA hidden. The local CLI-built packet also passed independent manifest verification.

| Evidence | SHA-256 |
| --- | --- |
| `artifacts/cpu/stage1-comparison-draft-20261201T2240Z/SHA256SUMS` | `8c6894f1a0a40ddcc18486139f0a73b51c11ace5f68b90eab2f8c2a55b0deda7` |
| `analysis/stage1_matched_overlay_lab_source_check_20261201T2240Z.json` | `80c56aa0aeec7668f52bcd283361512e5b9cad75242f917d5d2567a5e751bfe4` |
| `analysis/stage1_matched_packet_draft.py` | `c0553c2f8d5357a93f944af66102117ccf02bda5d0c757547f2dfd114d5d0efb` |
| `analysis/stage1_matched_case_inputs.py` | `eb02d6e7d30f3142b7686e4e457c4700cc8e214bab65feb843569608b0770f46` |
| `analysis/stage1_matched_case_worker.py` | `5f8ec027412335c7b342b704dcade9509fb252fcda8493e56713487fdb9e5fb0` |
| `analysis/stage1_matched_gpu_supervisor.py` | `821e43009a386ee2eb4b49b737558e959df49da610577a5dcc63aa4682f52b44` |
| `analysis/stage1_matched_memory.py` | `764e0f25d6554c340b021ce19f5422e2e0720748a616cb853b8e302e20e783f4` |
| `analysis/stage1_matched_case_receipt.py` | `1d47927aac3da964db900adc7df29e03f94258cb7f3d187446e7d7ff2afceda8` |
| `analysis/stage1_matched_timing_report.py` | `63e57f23bc8486a70c0963c5990da3624958e905b797a92f9ac5fd9c6fc866a1` |
| `tests/test_stage1_matched_packet_draft.py` | `e85954696694e424ffccdc75f617762d8d0bc5ce3d752b4fd3519f0bceb28c3f` |
| `tests/test_stage1_matched_gpu_supervisor.py` | `e5b23a6c69fbf8dc2d612f1f6972c10a07923bbd6bd9ccc5effe32328b54a2da` |
| `tests/test_stage1_matched_case_receipt.py` | `a45b5d61a743cb69f13656c045f31b243726114658d2bdbc9ca6bbce0017d6e1` |

## Owned jobs and readiness

Read-only SSH on `.80` found all recorded job PIDs absent (`1767590`, `1770788`, `1770800`, `1882733`, `1882734`, `1884100`, `1884101`, `1885801`, `1885802`, `1896125`, `1896126`). The last owned evaluator job was the successful CPU import audit with supervisor PID `1896125` and worker PID `1896126`, both exited 0, under `/rhome/satyam/projects/georeuse-vla/runs/stage1-comparison-python-import-audit-20261201T1913Z`. The last owned GPU job was the successful initialization witness with supervisor PID `1770788` and worker PID `1770800`, both exited 0, under `/rhome/satyam/projects/georeuse-vla/runs/stage1-policy-gpu-init-20261201T1220Z` on `.80` GPU 0. Its recorded release passed. The short packet transfer and read-only audit finished during this wake. There are no active owned jobs or fresh checkpoint staging runs.

The last filesystem poll returned 104,489,549,824 available bytes, 99% used, 12% inode use on NFS. Three fresh private copies require 47,817,478,197 bytes before log, cache and other writes. The host lacks the quota utility and the shared mount reading fluctuated during preparation. A full staging and deadline budget remains unverified. The prior witness checkpoint copy remains spent after its upstream configuration backup.

The launch ledger remains **5 PASS and 3 UNKNOWN**, covering query-level noninterference, staging capacity and worst-case duration, and the final run-specific matched protocol. The next admissible work must supply evidence for those gates before launching the matched conditions. A gate-completing live query control needs an independently justified scope and authorization under the existing launch guard. The historical production result remains **GeoReuse +2.39 ms/query versus official VLA-Cache with 24/24 successes each**. Formal Stage 1 remains **NOT CERTIFIED** with the authoritative acceptance contract absent. Final report, summary, slides and speaker notes await verified experiment results.

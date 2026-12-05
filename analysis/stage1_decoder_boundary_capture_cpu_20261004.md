# Decoder Boundary Capture CPU Contracts

## Result

4 October 2026, 16:40KST: observation/replay foundation complete, NOT evaluator
connected. Full contained server CPU suite passed539tests+67subtests in31.58s.
This includes19capture cases,38private-reference cases and16ledger cases.
Earlier55focused cases passed10.65s; subsequent age/restoration tests are covered
by the final full suite. Ruff/format/compile checks pass. No actual pretrained
model, simulator or GPU run; installed libraries and production policy unchanged.

New `georeuse/experiments/decoder_boundary_capture.py` registers removable
pre/post hooks on the pinned decoder and its actual first pruning layer2.
Explicit nonnested episode/query scopes capture private CPU snapshots of:

- Dense original multimodal input embeddings and actual attention mask.
- Actual layer2 entry hidden states, forwarded cache positions/position IDs,
  causal mask (including native SDPA None) and prefix OLD KV BEFORE layer2 writes.
- Actual layer2 output and prefix KV AFTER the successful original layer write.
- Before/after provisional slot metadata from a read-only ledger callback.

No extra model/sensor/step/update/config/RNG calls are made by observation.
Original outputs are never replaced by hooks. Partial/unsupported/repeated
calls, exhausted snapshot budget, source-weight changes and failed queries are
marked unknown; unsupported observation does not stop the original forward.
Private files use exclusive creation, query identities and SHA-256 checks.

## Isolation And Tests

Tests use actual pinned LlamaModel.forward/decoder/cache code with a small random
CPU model, BOTH eager and SDPA. CUDA event/synchronization are mocked ONLY in
the CPU test driver, not installed code or actual experiment execution. Native
pruning occurs at layer2. Original hidden states/KV, counters and RNG match the
unobserved control; actual after-write snapshots reproduce private conditioned
layer outputs/KV exactly. Source slot1 retains computationquery0 through queries
1/2 while actually forwarded slots refresh. This is synthetic contract evidence,
not a trained-model age/error distribution.

Reference allocation rejects a parameter/buffer estimate over2GiB BEFORE copying;
CPU snapshots have a1GiB total budget. Weak original-owner/parameter identity and
version witnesses, configuration/backend checks reject unrelated or changed
models without retaining strong live tensors. Private parameters/configuration/
buffers/KV are independently cloned. Actual GPU free-memory headroom and BF16
backend behavior still need launch-time guards and distinct validation.

Close capture hooks and restore the global cache observer BEFORE replay. This
order is tested: an installed cache update hook rejects private replay even
after capture.close(), and replay succeeds only after actual restoration.
Replay accepts only owned, known, successful query records with verified tensor
files. Initialization has only layers0/1 before layer2, so the conditioned OLD
layer2 reference is explicitly absent for that query; full-fresh prefix remains
separately labeled. No full-model or action reference is asserted.

Episode/reset identity, failure cleanup, nested/duplicate scopes, unknown
incomplete capture, repeated forward, file tampering, memory-budget failure,
source replacement/change, input preservation and restoration are covered.
No expanded-pool intervention, transport/rebase or evaluation tuning was added.

## Provisional Versus Committed Provenance

Initial full regression retained2failed/536passed/67subtests: the test callback
read committed ledger.layers during a live query. The ledger correctly commits
only at finish_query; that getter cannot describe actual mid-query writes.
The fix adds `CacheSlotLedger.pending_snapshot()`, an immutable read-only
PROVISIONAL view. It does not commit, reset, mutate or roll back metadata/tensors.
Failure still invalidates committed provenance. The snapshot is labeled as
provisional in the capture header; failed/unknown rows cannot become valid replay
evidence. Historical committed ledger reports and original age results are not
recomputed or silently changed. Failed full-suite XML remains preserved.

## Next Integration Gate

Add a separate explicit evaluator `--decoder-boundary-trace` opt-in, defaultNone
with no imports/allocation/hooks. Restrict initial integration to the existing
official/cache-epoch diagnostic and require its actual slot/query controller.
Construct the private reference BEFORE installing decoder/slot hooks; check
estimated bytes plus GPU free-memory margin before allocation. Associate scopes
with the slot controller's actual episode/query/image references and use the
provisional reader during writes, separately retaining query-commit status.

Test initialization/ownership, close ordering, exception/reset, actual input/
camera/slot associations and default no-op. All trace flags/manifests/summaries
must label instrumented runs; production timing parser must reject them. Replay
only after all live observation hooks are restored; retain raw unfavorable or
partial numerical data. Predeclare conditioned self-control and dense-reference
interpretation before GPU measurement. No automatic policy/action substitution.

After integration tests, a distinct short decoder shadow may be justified by
missing actual dense/layer-entry/OLD-KV evidence; existing1528captures lack those
tensors. Require fresh7host inventory, idle/foreignPID/UUID guards, unique root,
loaded-source pins, expected finish within the authorization and source/exit/
GPU-release verification. Do not repeat older frontend/sensor/renderer traces.

Original full research still requires deeper boundaries, aged-state transport,
action effects, independent quality evaluation and positive net latency benefit.
Latest production +2.39249ms remains overhead. This foundation is not Stage1
completion or a neural-safety/quality/FLOPs/speedup claim.

## Hashes

Capture `4d6d3a358f48a993f59ebee479045cb14bcf7954d6a2c0eee8d12ea923d93db5`.
Reference `f9a0a7ac0949487995c34f838e078ac1f46953851ba566cdc7f82dc6a795d601`.
Ledger `0f82da341aa795f5d81bb45115db581fda2b1d4fc4db080823df3bd6c695ab43`.
Capture test `2590ac5c9a2afc38f96cadd734e7bcc133fb2f0e6c15fe79997c779afb95a01f`.
Final full XML `f71f81f1361aa65047f5f952d8edec5e1ce883c0350df74b2722ac912e672b3a`.
Original SHA remains
`3523392f13c8a76eb0036312f348661f0a53807cbefd77af67a119ffb7d24ec6`.
All evidence mirrored; no active own GPU/test/session. Deadline19:38:33KST.

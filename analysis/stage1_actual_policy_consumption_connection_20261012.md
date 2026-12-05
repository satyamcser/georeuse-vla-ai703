# Stage 1 Actual-Policy Consumption Connection

Date:12October2026. Implementation: **1.133**.

## Result

The real full-policy launcher and private setup path now have a separate,
opt-in checkpoint-consumption contract. The launcher requires an independently
hash-bound JSON reference with exact private loader paths/counts and exact
installed model/head/proprio entry and BF16-byte denominators. `PrivateSetup`
joins that reference to the existing completed loader-call record and the same
`FullPolicyReader.summary` owner that produced the runtime source result.

Only the composite connection can set `checkpoint_consumption_verified=true`.
The loader, installed-weight and full-policy component summaries retain their
scoped false claims. A mismatch in path/count, installed denominator, policy
reader status, required runtime roles, tokenizer state or source pins latches
the connection invalid before policy queries. The legacy no-reference path is
unchanged and cannot claim consumption.

The guarded launcher deadline is updated only for the user-authorized window:
12October2026 16:56:25-21:56:25KST. Readiness now requires the consumption
reference hash binding, and the launcher refuses a completed condition whose
private status lacks the composite consumption proof.

## Verification

- Remote focused CPU suite, CUDA hidden/threads1/offline/contained paths:
  **56 passed +12 subtests**,5.69s.
- Remote expanded original-runtime baseline suite: **402 passed +314 subtests**,
  27.11s.
- Remote no-cache Ruff lint: pass. Ruff format check: pass for all four changed
  implementation/test files.
- Local Python compilation: pass. Local dependency-light execution reached
  40 passes;20 tests failed at collection/runtime only because local NumPy is
  absent, a previously recorded workstation limitation. No failed assertion
  from the new contract was observed locally.
- Initial remote format check correctly reported two files requiring formatting;
  the exact formatting changes were applied and the final check passed.

Changed source hashes:

- `baselines/vla_cache/run_libero_private_baseline.py`:
  `c69b427a695b50fa527a8fd64ac1cd7205bdaf85d7539c757709eca15d5896d8`
- `baselines/vla_cache/run_libero_full_policy_baseline.py`:
  `c1308a2e0a331e1f7d15750224d3ce60c3e713ffff94a98b0ab0e88594def357`
- `tests/test_baseline_private_entry.py`:
  `5b357aaff3bb60b0233712f54c92f006fb123ea92ebfd0e0a187bdb4f7c0da22`
- `tests/test_baseline_full_policy_launcher.py`:
  `52271bd58b9ad7c0e30b72211cf264c0ebbf19ca492ec4c47e6307b8eff98ff0`

Prior versions are preserved locally and remotely under
`artifacts/stage1_actual_policy_preedit_20261012T081000Z`.

## Boundary And Next Gate

This is CPU-tested connection logic, not actual private checkpoint consumption.
There has been no 15,939,159,399-byte staging, original policy initialization,
GPU import, `get_action`, inference, matched live cell or new neural outcome in
this window. Stage1 remains not certified.

Next, derive and pin the actual consumption reference from the saved independent
982-entry model and20-entry component books plus a new unique private-copy plan.
Then complete actual source/config/native/reference books, capacity and full-job
duration. Do not stage or launch while any required readiness gate is unknown.


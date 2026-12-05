# Stage 1 Actual-Policy Preparation Readiness

Date:12October2026. Implementation: **1.135**.

A separate contained CPU-only audit checked the exact1.134 preparation plan
before any private copy. The plan SHA-256 remained
`4cf5050bf4d301b197a4be48d5abefc1f069c6e65fd37bca6bf0048f9c452c06`.
The exclusive staging root was absent before and after the audit.

## Verified Result

- full source denominator:268/268 regular files with exact streaming hashes;
- copy size:15,939,159,399bytes;
- available bytes:1,980,302,884,864;
- required two-copy reserve:31,878,318,798bytes;
- available inodes:331,668,569;
- required active-file reserve:125inodes;
- complete source-pin elapsed time:77.366146709seconds;
- recorded remote PID:1804360, exited and absent after completion;
- audit exit:0;
- no private copy, model import/initialization, GPU use or inference.

Focused local validation passed3tests+2subtests in0.01s. Remote validation passed
3tests+2subtests in0.10s with CUDA hidden, one-thread/offline execution and
contained cache/temp/config paths. Final no-cache Ruff lint and format checks
pass. The first remote format check correctly stopped on two files; exact
format-only corrections were applied before the successful rerun.

Exact hashes:

- audit module `bb7ae9e274dd3c2fda9cc979adc7ed5812b22cce7f6f1e26bf6e08c38c3e5bb2`;
- tests `b2cbad52c98912c24f6f1d11e7f625a4c7852576ccc15449cd6fc8833f5644af`;
- intent `61d48a152308c7cb9a357381124916bba9fbe6cfb365462f92acba3bce71da33`;
- result `bc08ec2d240685ce12e15716db1f1d99c28794f629c4ca80c55eeb470bc2280c`;
- PID record `caf19f24ee9b657c698751b1dc04f94dee05b62e95a02da272e67a16b3aaf837`.

## Preserved Negatives And Scope

The first filesystem command used an unsupported combined `df --output`
selection; the corrected read-only inode query then succeeded. The first sync
also placed two owned pre-format copies at the remote repository root before the
correct target-path sync. They are inert regular files, retained under the
no-destructive-cleanup rule:

- `stage1_actual_policy_preparation_audit.py`, SHA-256
  `cf785e7676776b9df9d7733d18d9fbb0ded8254cf036de92013c6fbee015d6bb`;
- `test_stage1_actual_policy_preparation_audit.py`, SHA-256
  `e5818520f0d8befa6af6ccbad7782a2b45ccb25d037db0e4714310fec8680943`.

This passes only the pre-staging capacity, inode and source-integrity subgate.
It does not establish private-copy materialization/inode isolation, setup,
observation, workload, cleanup or mirror duration; actual full-policy
initialization/consumption and formal acceptance also remain unmeasured. No GPU
inventory or launch was performed. Stage1 is not certified.

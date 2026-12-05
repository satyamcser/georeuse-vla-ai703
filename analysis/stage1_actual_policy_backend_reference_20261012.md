# Stage 1 Actual-Policy Backend Reference

Date: 12 October 2026. Evidence revision: **1.138**.

A distinct two-process, CPU-only backend witness closed the standalone native
and flag declaration gap identified by Evidence1.137. Its intent fixed all nine
`FullPolicyReader.BACKEND_GETTERS`, the linear and SDPA export roles, and eleven
selected source hashes before either process imported Torch.

The first candidate process failed before backend import because the repository
root was absent from `sys.path` (PID2136829, exit1). That negative runroot is
preserved. A narrow explicit-root fix produced a candidate in a new runroot
(PID2137735, exit0). Its SHA-256 was fixed before a fresh validation process
(PID2138412, exit0) imported Torch. Validation matched all11 roles and all9
booleans, repeated `NativeBindingWitness.validate`, preserved Python/Torch RNG,
left CUDA uninitialized, and performed zero model initializations or inference
calls.

Validated flags were:

- cuDNN enabled true, benchmark false, deterministic false, allow-TF32 true;
- cuBLAS allow-TF32 false and deterministic algorithms false; and
- flash, memory-efficient and math SDPA all true.

Exact evidence:

- script SHA-256 `a3a0b6fa4b81b25ede2ca64546045bc8ffd9ecea158cb6d7c95753b1f8e5fee3`;
- intent SHA-256 `13d7c52eb89365f6d82cda89c0514b130d6f4d14199a430b780e096421fabd4b`;
- candidate SHA-256 `fca2aaa773590dec24cf963c24a7de7a064e36ba916c4255fef442d4e5c031c4`;
- validated SHA-256 `0b1b03c8ffd231cdd05fb1b0643d61311a6907f25cf287cdf566db65a0036b3f`.

The candidate and validation processes ran11:40:28-11:41:30UTC on host.81
with CUDA hidden and one-thread/offline containment. Both successful PIDs were
absent after completion. The only later `pgrep` match was the read-only check
shell itself.

Remote Ruff was attempted explicitly with no cache, but the selected environment
has no Ruff module and no existing Ruff executable was found in the project or
usual user-tool paths. Local `py_compile` passed and the executed remote script
completed; this does not substitute for a Ruff pass. No GPU launch depends on
this result.

This is a scoped CPU export/image/flag reference, not actual policy or backend
execution proof. Complete `runtime_sources`, the complete `expected_sources`
union, actual initialized-policy association, checkpoint consumption, six
duration phases and formal acceptance remain unresolved. No `policy_options`
book was emitted, no staging or GPU action occurred, and Stage1 is not
certified.

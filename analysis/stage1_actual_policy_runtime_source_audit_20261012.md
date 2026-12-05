# Stage 1 Actual-Policy Runtime-Source Audit

Date: 12 October 2026. Evidence revision: **1.140**.

The pinned `PrismaticRuntimeWitness` does not accept a source subset or broad
import closure. It compares the exact runtime-graph source dictionary plus its
reader callables against independently declared `runtime_sources`.

Six saved candidates were compared without importing or initializing a model:

| Candidate | Entries | Why it is not the exact actual runtime set |
|---|---:|---|
| Static provider sources | 14 | Source-derived inputs; no actual runtime graph |
| Tiny hybrid observation | 30 | Synthetic VLA/processor roots; explicitly not an independent live reference |
| Generated diagnostic sources | 86 | Config/Python diagnostic closure, not the runtime graph |
| Processor source book | 100 | Processor/import closure with unrelated files and no model graph |
| Generated import closure | 110 | Broad superset; exact equality rejects extra paths |
| Python reference source book | 84 diagnostic / 108 import | Declares only `GenerateConfig` and `initialize_model`; its own connected result marks the complete-policy and required-Python gates false |

The sets materially differ. For example, the static and tiny sets intersect in
only5 paths, with9 static-only and25 tiny-only paths. The generated diagnostic
set is86 paths while its broader import closure adds24 more. The processor book
is a100-path subset of that110-path import closure, which does not establish it
as the runtime-graph set.

There is also a direct byte-identity conflict for `processing_prismatic.py`:
the static upstream candidate is SHA-256 `2474a5c...`, while the actual dynamic
processor source is `0656358...`. Prior executable-AST equality and docstring-only
differences do not permit replacing one byte hash with the other in the exact
source contract.

The final saved Python-reference candidate does not close that gap. Its pinned
source book contains one class entry and one endpoint entry, while its connected
result records `complete_policy_reference_available=false`,
`required_python_gate_passed=false`, zero config constructions, zero initialize
calls and zero `get_action` calls. Its108-file import closure therefore cannot
be promoted into the exact resolved policy-role graph.

Therefore `runtime_sources` and the derived complete `expected_sources` union
remain unknown. No candidate was silently promoted and no `policy_options`
payload was emitted. An exact actual-policy runtime graph, with actual dynamic
source paths, must be independently declared before `FullPolicyReader`
construction. No import, staging, GPU, initialization or inference occurred;
Stage1 remains uncertified.

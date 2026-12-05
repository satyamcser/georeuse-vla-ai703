# Stage 1 Runtime-Source Derivability Contract

Date: 12 October 2026. Evidence revision: **1.141**.

The exact runtime-source set cannot be obtained by taking the union of prior
static, tiny or import-closure candidates. The pinned collectors require source
origins for every concrete registered child reached from the actual policy
roots, every non-object MRO class and selected method, actual decoder/attention
globals, vision wrappers, generated bindings and observer callables.

The independent provider contract already fixes the32 decoder layers,24/27
vision blocks, `LlamaSdpaAttention` branch and required scalar fields. It does
not declare the complete concrete registered child/alias graph, all MRO method
origins, the selected global origins or every actual dynamic source path. Those
omissions are membership omissions, not merely missing hashes.

Therefore no current artifact can build the exact source dictionary before
`FullPolicyReader` construction. In particular, combining the30-path synthetic
observation with14 static files would learn an inferred candidate from a tiny
fixture and still omit or add unknown concrete runtime members. AST equivalence
also cannot replace the actual dynamic processor byte path.

The minimum admissible next artifact is a source-pinned offline manifest that
derives the complete concrete registered architecture, MRO method origins,
selected globals, wrappers/generated bindings and dynamic path hashes from the
pinned configuration and every constructor branch. It must be complete before
the actual reader is constructed and then match the independently run actual
graph exactly. No such manifest exists in the current window.

Accordingly runtime and expected sources remain UNKNOWN. No source set was
guessed, no private staging/model initialization/GPU/inference occurred, and
Stage1 is not certified.

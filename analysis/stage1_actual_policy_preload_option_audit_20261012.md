# Stage 1 Actual-Policy Pre-Load Option Audit

Date: 12 October 2026. Evidence revision: **1.137**.

The exact `FullPolicyReader` constructor and the guarded launcher's
`run_connected` path were inspected at their pinned hashes before any hook,
import, initialization or staging action. The constructor has thirteen
keyword-only fields. Five are deliberately owned by the launcher and forbidden
from `policy_options`; `tokenizer_state_reference` is also replaced from a
pinned file by the launcher.

The remaining option book is not complete. Exact model/head/proprio references
and scoped provider/tokenizer records exist, but four required fields remain
unknown at the combined actual-policy scope:

- complete `runtime_sources` for the exact initialized tuple;
- complete `backend_native_reference` for all nine flag getters plus linear and
  SDPA;
- an independently declared complete nine-boolean `backend_flags` set; and
- the resulting complete `expected_sources` union.

The provider contract, weight references and tokenizer records are retained as
scoped declarations. They are not promoted to actual initialized-policy or
checkpoint-consumption proof. The prior native probe is specifically
insufficient because it records only `math-sin`, `torch-linear` and
`torch-sdpa`, while the reader requires the complete backend binding set.

Accordingly no `policy_options` payload was emitted. Emitting one by merging
the existing component books would silently turn candidate-discovered or
partial references into independent launch authority. The machine-readable
field matrix is
`analysis/stage1_actual_policy_preload_option_status_20261012.json`.

At 11:35:31 UTC the planned `.81` staging root remained absent and no prior own
GeoReuse process was active. No private copy, actual import, model initialize,
`get_action`, GPU action or inference occurred. Staging and GPU launch remain
inadmissible, and Stage 1 remains uncertified.
